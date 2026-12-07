"""
Document tools: read PDFs and images from S3, extract text via Bedrock vision or PyPDF.
"""

import base64
import io
import json
import logging
import os
from urllib.parse import urlparse

import boto3
from botocore.config import Config
from pypdf import PdfReader
from strands import tool

import image_cache
from tools.extract_utils import extract_any

logger = logging.getLogger(__name__)

# Long read timeout: PDF vision on Sonnet 5 can take 1-3 minutes for a large doc.
# Default botocore read_timeout is 60s, which caused ReadTimeoutError under load.
_BOTO_CONFIG = Config(read_timeout=600, connect_timeout=15, retries={"max_attempts": 2})

_BEDROCK = boto3.client(
    "bedrock-runtime",
    region_name=os.environ.get("AWS_REGION", "us-east-1"),
    config=_BOTO_CONFIG,
)
_S3 = boto3.client("s3", region_name=os.environ.get("AWS_REGION", "us-east-1"))

# Cheaper model for the async turn-1 summarization pass. Haiku on Bedrock via
# the US cross-region inference profile. Configurable via env for future swaps.
_SUMMARY_MODEL_ID = os.environ.get(
    "SUMMARY_MODEL_ID", "us.anthropic.claude-haiku-4-5-20251001-v1:0"
)
# Cap the extracted text we hand to Haiku so we stay inside a fast/cheap window
# even for large PDFs. Haiku 4.5 has a very large context; this is a cost cap.
_SUMMARY_INPUT_MAX_CHARS = int(os.environ.get("SUMMARY_INPUT_MAX_CHARS", "180000"))

_MEDIA_TYPES = {
    ".pdf":  "application/pdf",
    ".png":  "image/png",
    ".jpg":  "image/jpeg",
    ".jpeg": "image/jpeg",
    ".tiff": "image/tiff",
    ".tif":  "image/tiff",
    ".bmp":  "image/bmp",
    ".gif":  "image/gif",
    ".webp": "image/webp",
    # Modern Office XML — extracted with pure-Python libs (no LibreOffice).
    ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    ".pptx": "application/vnd.openxmlformats-officedocument.presentationml.presentation",
    ".xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
}


def _parse_s3_uri(s3_uri: str) -> tuple[str, str]:
    parsed = urlparse(s3_uri)
    return parsed.netloc, parsed.path.lstrip("/")


def _download_s3_bytes(bucket: str, key: str) -> bytes:
    resp = _S3.get_object(Bucket=bucket, Key=key)
    return resp["Body"].read()


@tool
def read_document_from_s3(
    s3_uri: str,
    extraction_prompt: str = "",  # deprecated/ignored: extraction is deterministic
) -> str:
    """Turn-1 ONLY: read a document from S3 and extract text using LOCAL LIBRARIES ONLY.

    Extraction is fully deterministic and does NOT call any model:
      - PDF          -> PyPDF text layer; pytesseract OCR for scanned pages
      - Images       -> pytesseract OCR
      - .docx        -> python-docx (text + tables + embedded-image inventory)
      - .doc/.ppt(x)/.xls(x)/.odt/.odp/.ods/.rtf -> LibreOffice -> PDF -> PDF path

    IMPORTANT: This is the once-per-file entry point.
    - If the file is already registered in the conversation (turn 2+), this tool
      refuses and directs you to `ask_document(file_id, question)`. Do NOT retry
      `read_document_from_s3` in that case.
    - After extraction, the full text is cached in the LRU, page rasters are
      pre-warmed in the background (for the image sentinel), and a background
      summarization job populates a compact summary so turn 2 answers instantly.
    - Vision (a model) is NEVER used here. It is reserved for the turn-2+
      `request_document_image` sentinel.

    Args:
        s3_uri: S3 URI of the document (e.g. s3://my-bucket/reports/annual.pdf).
        extraction_prompt: Deprecated and ignored (kept for backward compat).

    Returns:
        JSON with file_id, page count, extraction method, and full text content;
        or a redirect message if the document has already been read this
        conversation.
    """
    try:
        bucket, key = _parse_s3_uri(s3_uri)
        ext = os.path.splitext(key)[1].lower()
        media_type = _MEDIA_TYPES.get(ext)
        if not media_type:
            return json.dumps({"error": f"Unsupported file extension: {ext}"})

        file_bytes = _download_s3_bytes(bucket, key)
        file_id = image_cache.sha16(file_bytes)
        conv = image_cache.current_conversation()

        # Turn-2+ guard: if we already extracted this exact file in this
        # conversation, don't re-extract. Redirect the model to the cheap
        # summary-backed path.
        existing_text = image_cache.get_text(conv, file_id)
        if isinstance(existing_text, str) and existing_text.strip():
            logger.info("read_document_from_s3 SKIP file already cached "
                        "conv=%s file=%s -> ask_document", conv, file_id)
            return json.dumps({
                "status": "already_cached",
                "file_id": file_id,
                "filename": os.path.basename(key),
                "message": (
                    "This document is already loaded in this conversation. "
                    "Do NOT re-read it. Call "
                    f"`ask_document(file_id='{file_id}', question=<user question>)` "
                    "to answer from the cached summary. Escalate via "
                    "`request_document_text` (full text) or "
                    "`request_document_image` (visual details) only when needed."
                ),
            })

        # Deterministic, library-only extraction. NO model call here — vision is
        # reserved for the turn-2+ request_document_image sentinel.
        extracted = extract_any(file_bytes, ext)
        result = extracted["text"]

        # Seed the LRU with full text + rasters (background), then kick off the
        # background summarization so turn 2 has a summary ready.
        try:
            _register_document(bucket, key, file_bytes, media_type, extracted)
        except Exception:
            logger.debug("image_cache registration skipped", exc_info=True)

        return json.dumps({
            "file_id": file_id,
            "filename": os.path.basename(key),
            "pages": extracted.get("pages", 0),
            "used_ocr": extracted.get("used_ocr", False),
            "kind": extracted.get("kind"),
            "extraction": "library-only (no model call)",
            "content": result,
            "note": (
                "Text extracted deterministically. For follow-up questions this "
                f"conversation, call ask_document(file_id='{file_id}', question=...). "
                "For visual detail (figures, signatures, stamps, chart shapes), call "
                "request_document_image."
            ),
        })
    except Exception as exc:
        logger.exception("read_document_from_s3 failed for %s", s3_uri)
        return json.dumps({"error": str(exc)})


def _register_document(bucket: str, key: str, file_bytes: bytes,
                       media_type: str, extracted: dict) -> None:
    """Seed the cache with this file's deterministically-extracted text +
    metadata, then kick off background rasterization of every page (for the
    image sentinel) and a background summary (for turn-2 ask_document).

    `extracted` is the dict returned by extract_utils.extract_any:
      {text, pages, used_ocr, pdf_bytes, kind}
    """
    conv = image_cache.current_conversation()
    user = image_cache.current_user()
    file_id = image_cache.sha16(file_bytes)
    filename = os.path.basename(key)

    text = extracted.get("text") or ""
    pages = extracted.get("pages") or 0
    pdf_bytes = extracted.get("pdf_bytes")  # normalized PDF for rasterization
    kind = extracted.get("kind")
    has_text_layer = not extracted.get("used_ocr", False)

    image_cache.register_file(
        conversation_id=conv,
        file_id=file_id,
        user_id=user,
        meta={
            "file_id": file_id, "filename": filename, "content_type": media_type,
            "sha256": image_cache.sha16(file_bytes), "pages": pages,
            "has_text_layer": has_text_layer, "kind": kind,
            "s3_uri": f"s3://{bucket}/{key}",
        },
        text=text,
    )

    # Cache the normalized PDF so the image sentinel can rasterize Office docs
    # (which are not PDFs on S3) without re-running LibreOffice.
    if pdf_bytes:
        try:
            image_cache.set_pdf_bytes(conv, file_id, pdf_bytes)
        except Exception:
            logger.debug("pdf bytes cache skipped", exc_info=True)

    # Persist the cache-key manifest to AgentCore Memory so that if the microVM
    # is recycled, a new session can find these keys and read the tiers straight
    # from the durable Redis cache instead of re-extracting the document.
    try:
        from tools.agentcore_memory import store_cache_manifest
        store_cache_manifest(conv, user, {
            "file_id": file_id,
            "filename": filename,
            "s3_uri": f"s3://{bucket}/{key}",
            "pages": pages,
            "kind": kind,
            "keys": {
                "text": image_cache.key_text(file_id),
                "summary": image_cache.key_summary(file_id),
                "pdf": image_cache.key_pdf(file_id),
                "page_png": image_cache.key_page_png_pattern(file_id),
            },
        })
    except Exception:
        logger.debug("store_cache_manifest skipped", exc_info=True)

    # Fire-and-forget page rasterization so next-turn image questions skip the
    # raster step. Uses the normalized PDF bytes (works for pdf + office-as-pdf).
    if pdf_bytes and pages > 0:
        try:
            from tools.image_tools import prefetch_rasterization
            prefetch_rasterization(conv, file_id, pdf_bytes, pages)
        except Exception:
            logger.debug("prefetch_rasterization not scheduled", exc_info=True)

    # Fire-and-forget summary so turn 2 has a compact summary in the LRU.
    try:
        _prefetch_summary(conv, file_id, filename, text)
    except Exception:
        logger.debug("summary prefetch not scheduled", exc_info=True)

    # Fire-and-forget Haiku summarization so turn 2 has a compact summary
    # available in the LRU. Doesn't block turn 1 at all.
    try:
        _prefetch_summary(conv, file_id, os.path.basename(key), text)
    except Exception:
        logger.debug("summary prefetch not scheduled", exc_info=True)


# ---------------------------------------------------------------------------
# Background Haiku summarization: turn-1 fire-and-forget, populates
# file:{fid}:summary in the LRU so turn 2 answers from a cheap prefix.
# ---------------------------------------------------------------------------
import threading

_SUMMARY_PROMPT = (
    "You are producing a durable, reusable summary of a document that will be "
    "read by another agent to answer arbitrary follow-up questions and to decide "
    "which page images to load. Preserve specifics; do not editorialise.\n\n"
    "Return concise markdown with these sections in this order:\n"
    "1. **Title & one-line description**\n"
    "2. **Document outline** — headings/sections in order, each with a 1-line summary\n"
    "3. **Per-page topic index** — one line per page: `p<n>: <topic + key entities>`\n"
    "4. **Key facts** — bullet list of concrete facts, numbers, dates, names, decisions\n"
    "5. **Image Index** — a STRICT machine-readable table of every figure, chart, "
    "table, photo, diagram, signature, or stamp in the document. This is used to "
    "decide which page images to send to a vision model, so it must be accurate and "
    "complete. Use EXACTLY this pipe-delimited format, one row per visual, header "
    "included:\n"
    "```\n"
    "| page | type | description |\n"
    "| --- | --- | --- |\n"
    "| 3 | photo | aircraft on a runway |\n"
    "| 6 | chart | Revenue by quarter, 2024 |\n"
    "```\n"
    "   Rules for the Image Index: `page` is the integer page number; `type` is one "
    "of photo/chart/table/diagram/figure/signature/stamp/map; `description` is a "
    "short phrase. If the document has NO visual content, write exactly "
    "`| - | none | no images in this document |`. Never omit a page that contains "
    "a visual.\n"
    "6. **Open questions this summary cannot answer** — 3-5 bullets noting where the "
    "full text or the images would need to be consulted\n\n"
    "Do NOT add commentary, disclaimers, source citations, or a closing paragraph."
)


def _haiku_summarize(text: str) -> str:
    """Call Haiku (cheap) to produce the compact structured summary."""
    if not text or not text.strip():
        return ""
    trimmed = text[:_SUMMARY_INPUT_MAX_CHARS]
    resp = _BEDROCK.converse(
        modelId=_SUMMARY_MODEL_ID,
        messages=[{
            "role": "user",
            "content": [
                {"text": _SUMMARY_PROMPT},
                {"text": f"\n\n---\n\nDocument text:\n\n{trimmed}"},
            ],
        }],
        inferenceConfig={"maxTokens": 4096},
    )
    parts = resp["output"]["message"]["content"]
    return "".join(p.get("text", "") for p in parts).strip()


_summary_inflight: set[str] = set()
_summary_inflight_lock = threading.Lock()


def _prefetch_summary(conversation_id: str, file_id: str,
                      filename: str, full_text: str) -> None:
    """Fire a background thread that summarizes and caches the result.

    Guarded so only one summarization runs per file even if registration is
    triggered concurrently (the earlier double-fire race).
    """
    if not full_text or not full_text.strip():
        return
    if image_cache.get_summary(conversation_id, file_id):
        return  # already have one

    guard_key = f"{conversation_id}:{file_id}"
    with _summary_inflight_lock:
        if guard_key in _summary_inflight:
            return  # a summarization for this file is already running
        _summary_inflight.add(guard_key)

    def _bg():
        logger.info("[cache] SUMMARY start conv=%s file=%s model=%s chars_in=%d",
                    conversation_id, file_id, _SUMMARY_MODEL_ID, len(full_text))
        try:
            summary = _haiku_summarize(full_text)
            if summary:
                image_cache.set_summary(conversation_id, file_id, summary)
                logger.info("[cache] SUMMARY done conv=%s file=%s chars_out=%d",
                            conversation_id, file_id, len(summary))
            else:
                logger.warning("[cache] SUMMARY empty conv=%s file=%s",
                               conversation_id, file_id)
        except Exception:
            logger.exception("[cache] SUMMARY failed conv=%s file=%s",
                             conversation_id, file_id)
        finally:
            with _summary_inflight_lock:
                _summary_inflight.discard(guard_key)

    threading.Thread(target=_bg, daemon=True, name="haiku-summary").start()


@tool
def extract_text_from_pdf(s3_uri: str) -> str:
    """Extract the text layer from a PDF in S3 using PyPDF (no model call, very fast).

    Best used for text-native PDFs. Returns a JSON object with per-page text.
    If the PDF is image-based (scanned) and yields no text, returns a warning and
    recommends using read_document_from_s3 instead.

    Args:
        s3_uri: S3 URI of the PDF (e.g. s3://my-bucket/doc.pdf).

    Returns:
        JSON string: {"pages": [{"page": 1, "text": "..."}, ...], "total_pages": N}
        or {"error": "..."} if extraction fails.
    """
    try:
        bucket, key = _parse_s3_uri(s3_uri)
        file_bytes = _download_s3_bytes(bucket, key)
        reader = PdfReader(io.BytesIO(file_bytes))
        pages = []
        total_chars = 0
        for i, page in enumerate(reader.pages, start=1):
            text = page.extract_text() or ""
            pages.append({"page": i, "text": text.strip()})
            total_chars += len(text.strip())

        if total_chars < 50:
            return json.dumps({
                "warning": "PDF appears to be image-based (scanned). Use read_document_from_s3 for vision-based extraction.",
                "pages": pages,
                "total_pages": len(reader.pages),
            })

        return json.dumps({"pages": pages, "total_pages": len(reader.pages)})
    except Exception as exc:
        logger.exception("extract_text_from_pdf failed for %s", s3_uri)
        return json.dumps({"error": str(exc)})
