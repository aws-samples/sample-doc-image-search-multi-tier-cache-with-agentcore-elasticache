"""
Sentinel-gated document/image cache with a swappable backend.

Text is cheap and always loaded; expensive image bytes and vision results are
cached and only produced when a caller (the model, via request_document_image)
crosses the sentinel. Keyed by file content hash, indexed per conversation,
multiple files per conversation.

Backends (same CacheBackend surface):
  - RedisBackend  — Amazon ElastiCache for Redis. Durable across microVMs and
                    shared across sessions/replicas. Selected when
                    IMAGE_CACHE_BACKEND=redis and REDIS_ENDPOINT is set.
  - LRUBackend    — in-process OrderedDict. The FALLBACK: used when Redis is
                    unconfigured OR unreachable. Always available.

ResilientBackend wraps the primary (Redis) and, on any Redis error, transparently
serves from the local LRU so a cache outage never breaks the agent.

Config (env, all optional):
  IMAGE_CACHE_ENABLED       "true"/"false"  (default true)
  IMAGE_CACHE_BACKEND       "redis"/"lru"   (default "lru")
  REDIS_ENDPOINT            host            (ElastiCache primary endpoint)
  REDIS_PORT                int             (default 6379)
  REDIS_TLS                 "true"/"false"  (default true; ElastiCache in-transit enc)
  IMAGE_CACHE_MAX_BYTES     int             (default 512_000_000 = 512 MB, LRU only)
  IMAGE_CACHE_TTL_SECONDS   int             (default 0 = no expiry; used for both)
"""

import hashlib
import json
import logging
import os
import threading
import time
from collections import OrderedDict

logger = logging.getLogger(__name__)

ENABLED = os.environ.get("IMAGE_CACHE_ENABLED", "true").lower() != "false"
BACKEND_KIND = os.environ.get("IMAGE_CACHE_BACKEND", "lru").lower()
MAX_BYTES = int(os.environ.get("IMAGE_CACHE_MAX_BYTES", str(512_000_000)))
TTL_SECONDS = int(os.environ.get("IMAGE_CACHE_TTL_SECONDS", "0"))
REDIS_ENDPOINT = os.environ.get("REDIS_ENDPOINT", "")
REDIS_PORT = int(os.environ.get("REDIS_PORT", "6379"))
REDIS_TLS = os.environ.get("REDIS_TLS", "true").lower() != "false"
# Optional ElastiCache AUTH token. None (unset) -> no auth, same as before.
REDIS_AUTH_TOKEN = os.environ.get("REDIS_AUTH_TOKEN", "") or None


def sha16(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()[:16]


def phash(text: str) -> str:
    return hashlib.sha256((text or "").encode("utf-8")).hexdigest()[:12]


def _sizeof(value) -> int:
    if isinstance(value, (bytes, bytearray)):
        return len(value)
    if isinstance(value, str):
        return len(value.encode("utf-8"))
    if isinstance(value, (set, list, tuple)):
        return sum(_sizeof(v) for v in value) or 64
    if isinstance(value, dict):
        return len(json.dumps(value, default=str).encode("utf-8"))
    return 64


class LRUBackend:
    """Thread-safe, byte-bounded LRU cache with optional per-entry TTL.

    Also provides set operations (for the per-conversation file index) and
    string-keyed in-flight locks (thundering-herd guard).
    """

    def __init__(self, max_bytes: int = MAX_BYTES, ttl: int = TTL_SECONDS):
        self._max_bytes = max_bytes
        self._ttl = ttl
        self._store: "OrderedDict[str, tuple]" = OrderedDict()  # key -> (value, size, expiry)
        self._bytes = 0
        self._lock = threading.RLock()
        self._inflight: dict[str, threading.Lock] = {}
        self._inflight_guard = threading.Lock()
        self.hits = 0
        self.misses = 0
        self.evictions = 0

    # ---- core kv ----
    def _expired(self, expiry: float) -> bool:
        return expiry > 0 and time.time() > expiry

    def get(self, key: str):
        with self._lock:
            item = self._store.get(key)
            if item is None:
                self.misses += 1
                return None
            value, size, expiry = item
            if self._expired(expiry):
                del self._store[key]
                self._bytes -= size
                self.misses += 1
                return None
            self._store.move_to_end(key)
            self.hits += 1
            return value

    def set(self, key: str, value, ttl: int | None = None) -> None:
        size = _sizeof(value)
        # Do not cache a single entry larger than the whole budget (avoid thrash).
        if size > self._max_bytes:
            logger.warning("image_cache: entry %s (%d bytes) exceeds budget; not cached", key, size)
            return
        expiry = 0.0
        eff_ttl = self._ttl if ttl is None else ttl
        if eff_ttl and eff_ttl > 0:
            expiry = time.time() + eff_ttl
        with self._lock:
            if key in self._store:
                _, old_size, _ = self._store.pop(key)
                self._bytes -= old_size
            self._store[key] = (value, size, expiry)
            self._store.move_to_end(key)
            self._bytes += size
            self._evict_if_needed()

    def _evict_if_needed(self) -> None:
        while self._bytes > self._max_bytes and self._store:
            k, (_, size, _) = self._store.popitem(last=False)  # LRU end
            self._bytes -= size
            self.evictions += 1

    # ---- set ops (file index) ----
    def add_to_set(self, key: str, member: str) -> None:
        with self._lock:
            cur = self.get(key)
            s = set(cur) if isinstance(cur, (set, list)) else set()
            s.add(member)
            self.set(key, s)

    def get_set(self, key: str) -> set:
        cur = self.get(key)
        return set(cur) if isinstance(cur, (set, list)) else set()

    # ---- in-flight locks (thundering-herd guard) ----
    def _lock_for(self, key: str) -> threading.Lock:
        with self._inflight_guard:
            lk = self._inflight.get(key)
            if lk is None:
                lk = threading.Lock()
                self._inflight[key] = lk
            return lk

    def acquire_lock(self, key: str, ttl: float = 30) -> bool:
        return self._lock_for(f"lock:{key}").acquire(timeout=ttl)

    def release_lock(self, key: str) -> None:
        lk = self._lock_for(f"lock:{key}")
        if lk.locked():
            try:
                lk.release()
            except RuntimeError:
                pass

    def stats(self) -> dict:
        with self._lock:
            return {
                "backend": "lru",
                "entries": len(self._store),
                "bytes": self._bytes,
                "max_bytes": self._max_bytes,
                "hits": self.hits,
                "misses": self.misses,
                "evictions": self.evictions,
            }

    def entries(self) -> int:
        return len(self._store)


# ---------------------------------------------------------------------------
# RedisBackend — Amazon ElastiCache for Redis.
# Same surface as LRUBackend. Values are stored with a 1-byte type envelope so
# get() reconstructs the original Python type:
#   b'b' + raw    -> bytes
#   b's' + utf8   -> str
#   b'j' + json   -> dict/list
#   b'x' + json   -> set (json list, rehydrated to set)
# Locks use SET NX PX with a per-acquire token so release only clears our lock.
# ---------------------------------------------------------------------------
class RedisBackend:
    def __init__(self, host: str, port: int, tls: bool, ttl: int = TTL_SECONDS,
                 auth_token: str | None = None):
        import redis  # imported lazily so LRU-only deploys don't need the dep
        self._ttl = ttl
        kwargs = dict(
            host=host, port=port,
            ssl=tls, ssl_cert_reqs=None,
            socket_connect_timeout=3, socket_timeout=5,
            retry_on_timeout=True, health_check_interval=30,
        )
        # Only send a password when a token is configured; password=None (unset)
        # is treated by redis-py as "no auth", identical to prior behavior.
        if auth_token:
            kwargs["password"] = auth_token
        self._client = redis.Redis(**kwargs)
        self._lock_tokens: dict[str, bytes] = {}
        self._lock_guard = threading.Lock()
        self.hits = 0
        self.misses = 0
        # Fail fast if unreachable so the factory can fall back to LRU.
        self._client.ping()

    # ---- serialization envelope ----
    @staticmethod
    def _encode(value) -> bytes:
        if isinstance(value, (bytes, bytearray)):
            return b"b" + bytes(value)
        if isinstance(value, str):
            return b"s" + value.encode("utf-8")
        if isinstance(value, set):
            return b"x" + json.dumps(sorted(value), default=str).encode("utf-8")
        return b"j" + json.dumps(value, default=str).encode("utf-8")

    @staticmethod
    def _decode(raw: bytes):
        if not raw:
            return None
        tag, body = raw[:1], raw[1:]
        if tag == b"b":
            return body
        if tag == b"s":
            return body.decode("utf-8")
        if tag == b"x":
            return set(json.loads(body.decode("utf-8")))
        if tag == b"j":
            return json.loads(body.decode("utf-8"))
        return None

    def get(self, key: str):
        raw = self._client.get(key)
        if raw is None:
            self.misses += 1
            return None
        self.hits += 1
        return self._decode(raw)

    def set(self, key: str, value, ttl: int | None = None) -> None:
        eff = self._ttl if ttl is None else ttl
        data = self._encode(value)
        if eff and eff > 0:
            self._client.set(key, data, ex=eff)
        else:
            self._client.set(key, data)

    def add_to_set(self, key: str, member: str) -> None:
        # Native Redis SET so concurrent writers don't clobber each other.
        self._client.sadd(key + ":set", member)
        if self._ttl and self._ttl > 0:
            self._client.expire(key + ":set", self._ttl)

    def get_set(self, key: str) -> set:
        members = self._client.smembers(key + ":set")
        return {m.decode("utf-8") if isinstance(m, bytes) else m for m in members}

    def acquire_lock(self, key: str, ttl: float = 30) -> bool:
        token = _uuid.uuid4().bytes
        ok = self._client.set("lock:" + key, token, nx=True, px=int(ttl * 1000))
        if ok:
            with self._lock_guard:
                self._lock_tokens[key] = token
            return True
        return False

    def release_lock(self, key: str) -> None:
        with self._lock_guard:
            token = self._lock_tokens.pop(key, None)
        if token is None:
            return
        # Compare-and-delete so we never release a lock we no longer own.
        lua = ("if redis.call('get', KEYS[1]) == ARGV[1] then "
               "return redis.call('del', KEYS[1]) else return 0 end")
        try:
            self._client.eval(lua, 1, "lock:" + key, token)
        except Exception:
            pass

    def entries(self) -> int:
        try:
            return int(self._client.dbsize())
        except Exception:
            return -1

    def stats(self) -> dict:
        info = {}
        try:
            i = self._client.info("memory")
            info = {"used_memory": i.get("used_memory", 0)}
        except Exception:
            pass
        return {"backend": "redis", "entries": self.entries(),
                "hits": self.hits, "misses": self.misses, **info}


# ---------------------------------------------------------------------------
# ResilientBackend — Redis primary with automatic LRU fallback.
# Every operation tries Redis; on ANY Redis exception it logs once and serves
# from the local LRU so a cache outage degrades gracefully instead of erroring.
# ---------------------------------------------------------------------------
class ResilientBackend:
    def __init__(self, primary, fallback: "LRUBackend"):
        self._primary = primary
        self._fallback = fallback
        self._degraded = False

    def _trip(self, op: str, exc: Exception) -> None:
        if not self._degraded:
            logger.warning("[cache] Redis %s failed (%s) — falling back to LRU. "
                           "Further Redis errors suppressed.", op, exc)
            self._degraded = True

    def _recover(self) -> None:
        if self._degraded:
            logger.info("[cache] Redis recovered — using Redis again.")
            self._degraded = False

    def get(self, key: str):
        try:
            v = self._primary.get(key)
            self._recover()
            return v if v is not None else self._fallback.get(key)
        except Exception as exc:
            self._trip("get", exc)
            return self._fallback.get(key)

    def set(self, key: str, value, ttl: int | None = None) -> None:
        # Write-through: keep LRU warm so fallback has recent data too.
        self._fallback.set(key, value, ttl)
        try:
            self._primary.set(key, value, ttl)
            self._recover()
        except Exception as exc:
            self._trip("set", exc)

    def add_to_set(self, key: str, member: str) -> None:
        self._fallback.add_to_set(key, member)
        try:
            self._primary.add_to_set(key, member)
        except Exception as exc:
            self._trip("add_to_set", exc)

    def get_set(self, key: str) -> set:
        try:
            s = self._primary.get_set(key)
            self._recover()
            return s or self._fallback.get_set(key)
        except Exception as exc:
            self._trip("get_set", exc)
            return self._fallback.get_set(key)

    def acquire_lock(self, key: str, ttl: float = 30) -> bool:
        try:
            return self._primary.acquire_lock(key, ttl)
        except Exception as exc:
            self._trip("acquire_lock", exc)
            return self._fallback.acquire_lock(key, ttl)

    def release_lock(self, key: str) -> None:
        try:
            self._primary.release_lock(key)
        except Exception as exc:
            self._trip("release_lock", exc)
        try:
            self._fallback.release_lock(key)
        except Exception:
            pass

    def entries(self) -> int:
        try:
            return self._primary.entries()
        except Exception:
            return self._fallback.entries()

    def stats(self) -> dict:
        s = {"backend": "redis+lru-fallback", "degraded": self._degraded}
        try:
            s["redis"] = self._primary.stats()
        except Exception as exc:
            s["redis_error"] = str(exc)
        s["lru"] = self._fallback.stats()
        return s


# ---------------------------------------------------------------------------
# Backend factory: Redis (with LRU fallback) when configured & reachable,
# otherwise plain LRU. Never raises — a bad Redis config degrades to LRU.
# ---------------------------------------------------------------------------
import uuid as _uuid


def _build_backend():
    lru = LRUBackend()
    if BACKEND_KIND == "redis" and REDIS_ENDPOINT:
        try:
            redis_backend = RedisBackend(REDIS_ENDPOINT, REDIS_PORT, REDIS_TLS,
                                         auth_token=REDIS_AUTH_TOKEN)
            logger.info("[cache] Redis backend connected at %s:%d (tls=%s) — LRU fallback armed",
                        REDIS_ENDPOINT, REDIS_PORT, REDIS_TLS)
            return ResilientBackend(redis_backend, lru)
        except Exception as exc:
            logger.warning("[cache] Redis unavailable at %s:%d (%s) — using LRU only",
                           REDIS_ENDPOINT, REDIS_PORT, exc)
            return lru
    logger.info("[cache] LRU backend (in-process). Set IMAGE_CACHE_BACKEND=redis "
                "+ REDIS_ENDPOINT to enable Redis.")
    return lru


# Module-level singleton backend (single-worker container -> shared across tools).
_backend = _build_backend()
# Unique id for THIS Python process. If the same id appears across multiple
# turns of the same session, the microVM was preserved and the LRU is shared.
# If it changes between turns, the process (or module) was recycled.
_process_id = _uuid.uuid4().hex[:8]
logger.info("[cache] process_id=%s backend initialized max_bytes=%d ttl=%d",
            _process_id, MAX_BYTES, TTL_SECONDS)


def process_id() -> str:
    return _process_id


# ---------------------------------------------------------------------------
# Per-request context: the tools resolve the cache namespace from here.
# app.py sets conversation_id + user_id at the start of each invocation.
# ---------------------------------------------------------------------------
import contextvars

_ctx_conversation = contextvars.ContextVar("conversation_id", default="default")
_ctx_user = contextvars.ContextVar("user_id", default="default")
_ctx_model = contextvars.ContextVar("model_id", default="")


def set_request_context(conversation_id: str, user_id: str,
                        model_id: str | None = None) -> None:
    """Bind per-request ambient values so tools can pick them up without
    threading them through every call. Called by app.py at the start of
    each /invocations request.
    """
    _ctx_conversation.set(conversation_id or "default")
    _ctx_user.set(user_id or "default")
    _ctx_model.set(model_id or "")


def current_conversation() -> str:
    return _ctx_conversation.get()


def current_user() -> str:
    return _ctx_user.get()


def current_model() -> str:
    """Model id selected for THIS request (from the UI dropdown), or '' if unset."""
    return _ctx_model.get()


# ---------------------------------------------------------------------------
# Key builders
# ---------------------------------------------------------------------------
# The per-conversation index tracks which files belong to which chat.
def _k_files(conv): return f"conv:{conv}:files"
def _k_meta(conv, fid): return f"conv:{conv}:{fid}:meta"

# Content-heavy entries key by file_id alone (content hash) so the same file
# uploaded in two different sessions shares one cache entry. This is the
# whole point of caching for a small trusted team.
def _k_text(_conv, fid): return f"file:{fid}:text"
def _k_summary(_conv, fid): return f"file:{fid}:summary"
def _k_pdf(_conv, fid): return f"file:{fid}:pdf"
def _k_png(_conv, fid, page): return f"file:{fid}:page:{page}:png"
def _k_vision(_conv, fid, page, ph): return f"file:{fid}:page:{page}:vision:{ph}"
def _k_region(_conv, fid, rh, ph): return f"file:{fid}:region:{rh}:{ph}"


# ---------------------------------------------------------------------------
# Public API used by the tools
# ---------------------------------------------------------------------------
def register_file(conversation_id: str, file_id: str, user_id: str,
                  meta: dict, text: str | None) -> None:
    """Record a file under a conversation and seed its cheap text layer."""
    if not ENABLED:
        return
    _backend.add_to_set(_k_files(conversation_id), file_id)
    meta = dict(meta or {})
    meta.setdefault("file_id", file_id)
    meta.setdefault("user_id", user_id)
    _backend.set(_k_meta(conversation_id, file_id), meta)
    if text is not None:
        _backend.set(_k_text(conversation_id, file_id), text)


def list_files(conversation_id: str) -> list[dict]:
    if not ENABLED:
        return []
    out = []
    for fid in _backend.get_set(_k_files(conversation_id)):
        m = _backend.get(_k_meta(conversation_id, fid))
        if isinstance(m, dict):
            out.append(m)
    return out


def get_text(conversation_id: str, file_id: str) -> str | None:
    if not ENABLED:
        return None
    v = _backend.get(_k_text(conversation_id, file_id))
    return v if isinstance(v, str) else None


def set_summary(conversation_id: str, file_id: str, summary: str) -> None:
    """Cache the Haiku-generated compact summary for a file."""
    if ENABLED and isinstance(summary, str) and summary.strip():
        _backend.set(_k_summary(conversation_id, file_id), summary)
        logger.info("[cache] SUMMARY stored pid=%s file=%s chars=%d",
                    _process_id, file_id, len(summary))


def get_summary(conversation_id: str, file_id: str) -> str | None:
    if not ENABLED:
        return None
    v = _backend.get(_k_summary(conversation_id, file_id))
    return v if isinstance(v, str) else None


def set_pdf_bytes(conversation_id: str, file_id: str, pdf_bytes: bytes) -> None:
    """Cache the normalized PDF bytes for a file so the image sentinel can
    rasterize non-PDF inputs (Office docs) without re-converting.
    """
    if ENABLED and isinstance(pdf_bytes, (bytes, bytearray)) and pdf_bytes:
        _backend.set(_k_pdf(conversation_id, file_id), bytes(pdf_bytes))


def get_pdf_bytes(conversation_id: str, file_id: str) -> bytes | None:
    if not ENABLED:
        return None
    v = _backend.get(_k_pdf(conversation_id, file_id))
    return bytes(v) if isinstance(v, (bytes, bytearray)) else None


def find_file_by_id(conversation_id: str, file_id_prefix: str) -> dict | None:
    """Resolve a short file id (prefix ok) to its meta, scoped to this conversation."""
    if not ENABLED:
        return None
    fid = (file_id_prefix or "").strip().lower()
    for m in list_files(conversation_id):
        cand = str(m.get("file_id", "")).lower()
        if cand == fid or cand.startswith(fid) or fid.startswith(cand):
            return m
    return None


def find_file_by_s3_uri(conversation_id: str, s3_uri: str) -> dict | None:
    """Resolve an s3_uri to its cached meta so the image sentinel can serve from
    cache without re-downloading the file to compute its content hash.
    """
    if not ENABLED or not s3_uri:
        return None
    target = s3_uri.strip()
    for m in list_files(conversation_id):
        if str(m.get("s3_uri", "")).strip() == target:
            return m
    return None


def get_page_png(conversation_id: str, file_id: str, page: int) -> bytes | None:
    """Return a cached rasterized page PNG if present (no compute)."""
    if not ENABLED:
        return None
    v = _backend.get(_k_png(conversation_id, file_id, page))
    return bytes(v) if isinstance(v, (bytes, bytearray)) else None


# Public key builders — used to record a file's cache-key manifest in
# AgentCore Memory so keys survive a microVM recycle.
def key_text(file_id: str) -> str: return _k_text(None, file_id)
def key_summary(file_id: str) -> str: return _k_summary(None, file_id)
def key_pdf(file_id: str) -> str: return _k_pdf(None, file_id)
def key_page_png_pattern(file_id: str) -> str: return f"file:{file_id}:page:{{n}}:png"


def get_text_context(conversation_id: str, max_chars: int = 120_000) -> str:
    """Concatenated cheap text for all files in the conversation (the fast path)."""
    if not ENABLED:
        return ""
    chunks = []
    for m in list_files(conversation_id):
        fid = m.get("file_id")
        t = get_text(conversation_id, fid)
        if t:
            chunks.append(f"### {m.get('filename', fid)}\n{t}")
    joined = "\n\n".join(chunks)
    return joined[:max_chars]


def get_or_rasterize(conversation_id: str, file_id: str, page: int, raster_fn) -> bytes:
    """Return cached PNG bytes for a page, or compute via raster_fn() on miss.

    raster_fn() -> bytes. Prompt-independent, so no prompt hash in the key.
    """
    key = _k_png(conversation_id, file_id, page)
    if ENABLED:
        cached = _backend.get(key)
        if isinstance(cached, (bytes, bytearray)):
            logger.info("[cache] HIT raster pid=%s entries=%d key=%s file=%s page=%s",
                        _process_id, _backend.entries(), key, file_id, page)
            return bytes(cached)
        got = _backend.acquire_lock(key)
        try:
            cached = _backend.get(key)  # recheck after lock
            if isinstance(cached, (bytes, bytearray)):
                logger.info("[cache] HIT raster pid=%s entries=%d key=%s file=%s page=%s",
                            _process_id, _backend.entries(), key, file_id, page)
                return bytes(cached)
            logger.info("[cache] MISS raster pid=%s entries=%d key=%s file=%s page=%s -> computing",
                        _process_id, _backend.entries(), key, file_id, page)
            data = raster_fn()
            _backend.set(key, data)
            return data
        finally:
            if got:
                _backend.release_lock(key)
    return raster_fn()


def get_or_vision(conversation_id: str, file_id: str, ref: str,
                  prompt: str, vision_fn) -> str:
    """Return a cached vision result for (file, ref, prompt), or compute on miss.

    ref identifies the page ("page:4") or region ("region:<hash>"); prompt is
    hashed into the key so different questions do not collide.
    """
    ph = phash(prompt)
    if ref.startswith("region:"):
        key = _k_region(conversation_id, file_id, ref.split(":", 1)[1], ph)
    else:
        page = ref.split(":", 1)[1] if ":" in ref else ref
        key = _k_vision(conversation_id, file_id, page, ph)
    if ENABLED:
        cached = _backend.get(key)
        if isinstance(cached, str):
            logger.info("[cache] HIT vision pid=%s entries=%d key=%s file=%s ref=%s ph=%s",
                        _process_id, _backend.entries(), key, file_id, ref, ph)
            return cached
        got = _backend.acquire_lock(key)
        try:
            cached = _backend.get(key)
            if isinstance(cached, str):
                logger.info("[cache] HIT vision pid=%s entries=%d key=%s file=%s ref=%s ph=%s",
                            _process_id, _backend.entries(), key, file_id, ref, ph)
                return cached
            logger.info("[cache] MISS vision pid=%s entries=%d key=%s file=%s ref=%s ph=%s -> computing",
                        _process_id, _backend.entries(), key, file_id, ref, ph)
            result = vision_fn()
            if isinstance(result, str):
                _backend.set(key, result)
            return result
        finally:
            if got:
                _backend.release_lock(key)
    return vision_fn()


def get_generic(key: str):
    return _backend.get(key) if ENABLED else None


def set_generic(key: str, value) -> None:
    if ENABLED:
        _backend.set(key, value)


def stats() -> dict:
    return _backend.stats()
