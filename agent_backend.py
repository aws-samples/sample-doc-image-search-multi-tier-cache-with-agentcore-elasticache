"""
Backend helpers for the Document Processing Agent Streamlit app.

Kept UI-free so it can be imported and tested headlessly. Handles:
  - loading config from CloudFormation stack outputs
  - S3 uploads, presigned URLs, artifact discovery
  - session registry persisted in S3
  - streaming invocation of the AgentCore runtime
"""

import json
import os
import re
import uuid
from datetime import datetime, timezone

import boto3
from botocore.config import Config

STACK_NAME = os.environ.get("DOC_AGENT_STACK", os.environ.get("STACK", "multi-tier-cache-agent"))
AWS_REGION = os.environ.get("AWS_REGION", "us-east-1")

SESSION_PREFIX = "webapp/sessions/"
UPLOAD_PREFIX = "webapp/uploads/"
ARTIFACT_PREFIX = "webapp/artifacts/"
PRESIGN_TTL = 3600


MCP_STACK_NAME = os.environ.get("ARTIFACT_MCP_STACK", "artifact-mcp")


def load_config():
    cfn = boto3.client("cloudformation", region_name=AWS_REGION)
    outputs = {
        o["OutputKey"]: o["OutputValue"]
        for o in cfn.describe_stacks(StackName=STACK_NAME)["Stacks"][0].get("Outputs", [])
    }
    # Optionally discover the artifact MCP runtime id so the UI can pull its logs
    mcp_runtime_id = ""
    try:
        mcp_out = {
            o["OutputKey"]: o["OutputValue"]
            for o in cfn.describe_stacks(StackName=MCP_STACK_NAME)["Stacks"][0].get("Outputs", [])
        }
        mcp_runtime_id = mcp_out.get("McpRuntimeId", "")
    except Exception:
        pass
    return {
        "bucket": outputs["DocumentsBucket"],
        "runtime_arn": outputs["AgentRuntimeArn"],
        "runtime_id": outputs["AgentRuntimeId"],
        "memory_id": outputs.get("AgentMemoryId", ""),
        "mcp_runtime_id": mcp_runtime_id,
        "region": AWS_REGION,
    }


def s3_client():
    return boto3.client("s3", region_name=AWS_REGION)


def agent_client():
    return boto3.client(
        "bedrock-agentcore", region_name=AWS_REGION,
        config=Config(read_timeout=900, connect_timeout=15, retries={"max_attempts": 1}),
    )


def runtime_session_id(conversation_id: str) -> str:
    """AgentCore requires runtimeSessionId >= 33 chars."""
    base = f"webapp-{conversation_id}"
    return (base + "0" * 33)[:64]


# ----------------------------------------------------------------------------
# Session registry (persisted in S3)
# ----------------------------------------------------------------------------
def new_session(title: str | None = None, model_id: str | None = None,
                backend: str | None = None) -> dict:
    cid = uuid.uuid4().hex[:12]
    now = datetime.now(timezone.utc).isoformat()
    return {
        "conversation_id": cid,
        "title": title or "New chat",
        "model_id": model_id or "",
        "backend": backend or "",
        "created_at": now,
        "updated_at": now,
        "messages": [],
    }


def list_sessions(s3, bucket) -> list[dict]:
    sessions = []
    resp = s3.list_objects_v2(Bucket=bucket, Prefix=SESSION_PREFIX)
    for obj in resp.get("Contents", []):
        if not obj["Key"].endswith(".json"):
            continue
        try:
            body = s3.get_object(Bucket=bucket, Key=obj["Key"])["Body"].read()
            sessions.append(json.loads(body))
        except Exception:
            continue
    sessions.sort(key=lambda s: s.get("updated_at", ""), reverse=True)
    return sessions


def load_session(s3, bucket, conversation_id: str) -> dict | None:
    try:
        body = s3.get_object(Bucket=bucket, Key=f"{SESSION_PREFIX}{conversation_id}.json")["Body"].read()
        return json.loads(body)
    except Exception:
        return None


def save_session(s3, bucket, session: dict) -> None:
    session["updated_at"] = datetime.now(timezone.utc).isoformat()
    s3.put_object(
        Bucket=bucket, Key=f"{SESSION_PREFIX}{session['conversation_id']}.json",
        Body=json.dumps(session).encode(), ContentType="application/json",
    )


def delete_session(s3, bucket, conversation_id: str) -> None:
    try:
        s3.delete_object(Bucket=bucket, Key=f"{SESSION_PREFIX}{conversation_id}.json")
    except Exception:
        pass


# ----------------------------------------------------------------------------
# S3 helpers
# ----------------------------------------------------------------------------
def upload_file(s3, bucket, conversation_id, name, data, content_type=None) -> str:
    safe_name = re.sub(r"[^A-Za-z0-9._-]", "_", name)
    key = f"{UPLOAD_PREFIX}{conversation_id}/{safe_name}"
    s3.put_object(Bucket=bucket, Key=key, Body=data,
                  ContentType=content_type or "application/octet-stream")
    return f"s3://{bucket}/{key}"


def presign(s3, bucket, key: str, ttl: int = PRESIGN_TTL) -> str:
    return s3.generate_presigned_url(
        "get_object", Params={"Bucket": bucket, "Key": key}, ExpiresIn=ttl)


def list_new_artifacts(s3, bucket, conversation_id, since_ts) -> list[dict]:
    prefix = f"{ARTIFACT_PREFIX}{conversation_id}/"
    out = []
    resp = s3.list_objects_v2(Bucket=bucket, Prefix=prefix)
    for obj in resp.get("Contents", []):
        if obj["LastModified"].timestamp() >= since_ts - 2:
            out.append({"key": obj["Key"], "label": obj["Key"].split("/")[-1]})
    return out


def artifact_dir_uri(bucket, conversation_id) -> str:
    return f"s3://{bucket}/{ARTIFACT_PREFIX}{conversation_id}/"


# ----------------------------------------------------------------------------
# Agent invocation (SSE streaming)
# ----------------------------------------------------------------------------
def invoke_agent_stream(agent, cfg, conversation_id, prompt, s3_uri=None, model_id=None):
    payload = {"prompt": prompt, "user_id": f"webapp-{conversation_id}", "stream": True}
    if s3_uri:
        payload["s3_uri"] = s3_uri
    if model_id:
        payload["model_id"] = model_id
    resp = agent.invoke_agent_runtime(
        agentRuntimeArn=cfg["runtime_arn"],
        runtimeSessionId=runtime_session_id(conversation_id),
        qualifier="DEFAULT",
        payload=json.dumps(payload).encode(),
        contentType="application/json",
        accept="text/event-stream",
    )
    body = resp["response"]
    raw = body.read() if hasattr(body, "read") else b"".join(
        e.get("chunk", {}).get("bytes", b"") for e in body)
    text = raw.decode("utf-8") if isinstance(raw, (bytes, bytearray)) else str(raw)
    for line in text.splitlines():
        line = line.strip()
        if not line.startswith("data:"):
            continue
        data = line[len("data:"):].strip()
        try:
            obj = json.loads(data)
            if "error" in obj:
                yield f"\n\n**Error:** {obj['error']}"
            else:
                yield obj.get("event", "")
        except Exception:
            yield data


# ----------------------------------------------------------------------------
# CloudWatch logs — surface the agent's real tool-call steps
# ----------------------------------------------------------------------------
def logs_client():
    return boto3.client("logs", region_name=AWS_REGION)


def _runtime_log_group(runtime_id: str) -> str:
    return f"/aws/bedrock-agentcore/runtimes/{runtime_id}-DEFAULT"


import re as _re

# Tools that live on the remote MCP artifact server (used to tag origin in the UI)
MCP_ARTIFACT_TOOLS = {
    "create_chart", "generate_pdf", "generate_html", "generate_docx", "generate_pptx",
    "generate_json", "edit_json", "edit_text_artifact", "regenerate_from_markdown",
    "read_artifact", "list_artifacts",
}

# Regex for image_cache hit/miss log lines emitted by image_cache.py.
# Format:
#   [cache] HIT  raster key=file:<id>:... file=<id> page=<n>
#   [cache] MISS raster key=file:<id>:... file=<id> page=<n> -> computing
#   [cache] HIT  vision key=file:<id>:... file=<id> ref=<page:n|region:h> ph=<hash>
#   [cache] MISS vision key=file:<id>:... file=<id> ref=<page:n|region:h> ph=<hash>
_CACHE_RE = _re.compile(
    r"\[cache\]\s+(?P<result>HIT|MISS)\s+(?P<kind>\w+)"
    r".*?file=(?P<file>\S+)"
    r"(?:.*?page=(?P<page>\S+))?"
    r"(?:.*?ref=(?P<ref>\S+))?"
)

# Local tools that log completion; used to detect step boundaries when Strands
# doesn't emit a "Tool #N completed" line.
_STEP_COMPLETION_PATTERNS = [
    "Chart rendered", "PDF report written", "Memory stored", "Memory retrieved",
    "Session persisted", "Session restored",
]

_STEP_PATTERNS = [
    "Tool #", "generate_chart", "generate_pdf_report", "read_document_from_s3",
    "extract_text_from_pdf", "read_image_from_s3", "extract_images_from_pdf",
    "analyze_image_regions", "agentcore_store_memory", "agentcore_retrieve_memory",
    "ERROR", "Exception", "Traceback",
] + _STEP_COMPLETION_PATTERNS

_TOOL_RE = _re.compile(r"Tool\s*#(\d+):\s*(\S+)")


def fetch_run_events(logs, runtime_id: str, start_ms: int, end_ms: int,
                     limit: int = 300) -> list[dict]:
    """Return raw container log events in [start_ms, end_ms]. Empty on any error."""
    group = _runtime_log_group(runtime_id)
    events = []
    try:
        kwargs = {
            "logGroupName": group,
            "startTime": max(0, start_ms - 2000),
            "endTime": end_ms + 2000,
            "limit": limit,
        }
        token = None
        for _ in range(5):
            if token:
                kwargs["nextToken"] = token
            resp = logs.filter_log_events(**kwargs)
            events.extend(resp.get("events", []))
            token = resp.get("nextToken")
            if not token:
                break
    except Exception:
        return []
    events.sort(key=lambda e: e.get("timestamp", 0))
    return events


def fetch_mcp_events(logs, mcp_runtime_id: str, start_ms: int, end_ms: int,
                     limit: int = 200) -> list[dict]:
    """Fetch the artifact MCP server's log events for the same window."""
    if not mcp_runtime_id:
        return []
    return fetch_run_events(logs, mcp_runtime_id, start_ms, end_ms, limit)


def extract_cache_activity(events: list[dict]) -> dict:
    """Return a summary of document cache activity from the same log window.

    Covers all cache kinds emitted by the tools:
      summary  (ask_document — Haiku summary hit/miss)
      text     (ask_document fallback / request_document_text — full-text hit/miss)
      raster   (page PNG rasterization hit/miss)
      vision   (per-page/region vision result hit/miss)

    {
      "hits": int, "misses": int,
      "by_kind": {"<kind>": {"hit": n, "miss": n}, ...},
      "detail": [{"result": "HIT"|"MISS", "kind": str, "file": str,
                   "page": str|None, "ref": str|None}]
    }
    """
    hits = 0
    misses = 0
    by_kind: dict[str, dict[str, int]] = {}
    detail: list[dict] = []
    for e in events:
        msg = (e.get("message") or "").strip()
        if "[cache]" not in msg:
            continue
        m = _CACHE_RE.search(msg)
        if not m:
            continue
        result = m.group("result")
        kind = m.group("kind")
        entry = {
            "result": result, "kind": kind,
            "file": m.group("file"),
            "page": m.group("page"),
            "ref": m.group("ref"),
        }
        detail.append(entry)
        by_kind.setdefault(kind, {"hit": 0, "miss": 0})
        if result == "HIT":
            hits += 1
            by_kind[kind]["hit"] += 1
        else:
            misses += 1
            by_kind[kind]["miss"] += 1
    return {"hits": hits, "misses": misses, "by_kind": by_kind, "detail": detail}


def extract_steps(events: list[dict], mcp_events: list[dict] | None = None) -> list[dict]:
    """Extract a structured, timed list of agent steps from container logs.

    Returns a list of {name, origin, started_at, duration_ms, detail?} dicts.
    Origin is 'mcp' for tools that run on the remote artifact MCP server,
    'local' for in-container tools, and 'other' for miscellaneous events.
    """
    mcp_events = mcp_events or []
    # Correlate remote MCP CallToolRequest events by timestamp so we can attribute
    # each Tool #N call to the MCP server when appropriate.
    mcp_call_times = sorted(
        e["timestamp"] for e in mcp_events
        if "CallToolRequest" in (e.get("message") or "")
    )

    steps: list[dict] = []
    prev_ts: int | None = None

    for e in events:
        msg = (e.get("message") or "").strip()
        ts = e.get("timestamp", 0)
        if not msg or "GET /ping" in msg:
            continue

        m = _TOOL_RE.search(msg)
        if m:
            tool_name = m.group(2)
            origin = "mcp" if tool_name in MCP_ARTIFACT_TOOLS else "local"
            # Correlate with an MCP CallToolRequest within +/- 5 seconds
            if origin == "mcp":
                near = any(abs(mct - ts) <= 5000 for mct in mcp_call_times)
                if not near:
                    origin = "local"  # be honest if we can't confirm remote call
            # Finalize previous step's duration
            if steps and steps[-1].get("_end_ts") is None:
                steps[-1]["duration_ms"] = ts - steps[-1]["_start_ts"]
                steps[-1]["_end_ts"] = ts
            steps.append({
                "name": tool_name, "origin": origin,
                "started_at": ts, "duration_ms": None,
                "_start_ts": ts, "_end_ts": None,
            })
            prev_ts = ts
            continue

        # Completion / info lines close out the current step
        if any(p in msg for p in _STEP_COMPLETION_PATTERNS) and steps:
            steps[-1]["_end_ts"] = ts
            steps[-1]["duration_ms"] = ts - steps[-1]["_start_ts"]
            # Extract a short detail (strip the log prefix)
            steps[-1]["detail"] = msg.split(" ", 3)[-1][:160] if " " in msg else msg[:160]
            continue

        if any(p in msg for p in ["ERROR", "Exception", "Traceback"]) and steps:
            steps[-1]["error"] = msg[:200]

    # Finalize any dangling step against the run's end
    if steps and steps[-1].get("_end_ts") is None:
        end_ts = events[-1].get("timestamp", steps[-1]["_start_ts"])
        steps[-1]["duration_ms"] = end_ts - steps[-1]["_start_ts"]
        steps[-1]["_end_ts"] = end_ts

    # Strip internal keys
    for s in steps:
        s.pop("_start_ts", None)
        s.pop("_end_ts", None)
    return steps
