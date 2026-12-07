"""
Turn-2+ document tools: answer from the LRU-cached Haiku summary, and a sentinel
tool to escalate to full text when the summary is insufficient.

Design:
- Turn 1 uses `read_document_from_s3` (heavy vision extract). That tool seeds
  the LRU with full text and fires a Haiku summarization job in the background.
- Turn 2+ calls `ask_document(file_id, question)`. This tool loads the summary
  from the LRU (falling back to full text if the summary is still in flight)
  and asks Haiku the question against that context. Cheap and fast.
- If the summary is insufficient, the model calls `request_document_text` to
  pull the full text from the LRU. If images are needed, the model calls
  `request_document_image` (already in image_tools.py).
"""

import json
import logging
import os
import time

import boto3
from botocore.config import Config
from strands import tool

import image_cache

logger = logging.getLogger(__name__)

_BOTO_CONFIG = Config(read_timeout=300, connect_timeout=15, retries={"max_attempts": 2})
_BEDROCK = boto3.client(
    "bedrock-runtime",
    region_name=os.environ.get("AWS_REGION", "us-east-1"),
    config=_BOTO_CONFIG,
)

# Default answering model when the caller (Streamlit dropdown) has not picked one.
# The summarization job (turn-1 background) still uses Haiku unconditionally to
# keep that cost floor low; only the Q&A path honours the user's selection.
_DEFAULT_ANSWER_MODEL_ID = os.environ.get(
    "ASK_DOCUMENT_MODEL_ID", "us.anthropic.claude-sonnet-5"
)
# Fallback to the full text costs more; still bounded to keep it cheap.
_MAX_TEXT_CHARS = int(os.environ.get("ASK_DOCUMENT_MAX_TEXT_CHARS", "180000"))
# Poll the summary briefly on turn-2 if it's still generating.
_SUMMARY_WAIT_SECONDS = int(os.environ.get("ASK_DOCUMENT_SUMMARY_WAIT_SEC", "8"))


def _selected_model() -> str:
    """Model id chosen by the user via the UI dropdown for THIS request.

    Falls back to the env-configured default. Never uses hard-coded Haiku here —
    Haiku is only for the fire-and-forget summarization step in document_tools.
    """
    return image_cache.current_model() or _DEFAULT_ANSWER_MODEL_ID


_ANSWER_SYSTEM_PROMPT = (
    "You are answering a user's question about a document you have not seen. "
    "You are given a compact structured summary of that document (and, if "
    "escalated, the full extracted text). Answer directly, cite page numbers "
    "when the summary or text supports it, and if the provided context is "
    "insufficient say so plainly with one line explaining what you would need "
    "(e.g. 'the full text of section X' or 'the image on page N'). "
    "Do not invent details. Keep the answer focused on the question."
)


def _wait_for_summary(conversation_id: str, file_id: str) -> str | None:
    """Poll the LRU briefly for a summary that's still being generated."""
    deadline = time.time() + _SUMMARY_WAIT_SECONDS
    while time.time() < deadline:
        s = image_cache.get_summary(conversation_id, file_id)
        if s:
            return s
        time.sleep(0.5)
    return image_cache.get_summary(conversation_id, file_id)


def _resolve_file(conversation_id: str, file_id: str) -> tuple[dict | None, str]:
    meta = image_cache.find_file_by_id(conversation_id, file_id)
    if not meta:
        files = image_cache.list_files(conversation_id)
        available = ", ".join(f"{m.get('file_id')} ({m.get('filename')})" for m in files) or "none"
        return None, available
    return meta, ""


def _bedrock_answer(context_label: str, context_text: str, question: str) -> str:
    """One Converse call using the per-request selected model. Small context in, small answer out."""
    model_id = _selected_model()
    logger.info("[ask_document] answering with model=%s", model_id)
    resp = _BEDROCK.converse(
        modelId=model_id,
        system=[{"text": _ANSWER_SYSTEM_PROMPT}],
        messages=[{
            "role": "user",
            "content": [
                {"text": f"[{context_label}]\n\n{context_text}"},
                {"text": f"\n\n---\n\nUser question:\n\n{question}"},
            ],
        }],
        inferenceConfig={"maxTokens": 2048},
    )
    parts = resp["output"]["message"]["content"]
    return "".join(p.get("text", "") for p in parts).strip()


@tool
def ask_document(file_id: str, question: str) -> str:
    """DEFAULT turn-2+ tool: answer a question about an already-loaded document.

    Reads the compact structured summary from the in-container LRU cache
    (populated by a background Haiku job during turn 1) and asks the
    user-selected model to answer the question against that summary. Does
    not re-read the file from S3, does not run vision.

    If the summary does not contain enough detail, this tool will say so. In
    that case call `request_document_text(file_id)` for the full extracted
    text, or `request_document_image(s3_uri, pages=..., question=...)` if the
    answer requires visual inspection.

    Args:
        file_id:  Short file id returned when the document was first loaded
                  (also visible in the "already_cached" response from
                  read_document_from_s3). A short prefix is accepted.
        question: The user's question about the document.

    Returns:
        A concise answer, or a message asking for escalation to text/image.
    """
    conv = image_cache.current_conversation()
    meta, available = _resolve_file(conv, file_id)
    if not meta:
        return json.dumps({
            "error": f"file_id '{file_id}' not found in this conversation",
            "available_files": available,
            "hint": "Call read_document_from_s3(s3_uri) first to load a new document.",
        })

    fid = meta["file_id"]
    summary = image_cache.get_summary(conv, fid)
    if summary:
        logger.info("[cache] HIT summary pid=%s file=%s",
                    image_cache.process_id(), fid)
    else:
        # Summary might still be in flight from the background thread.
        logger.info("[cache] MISS summary pid=%s file=%s -> waiting",
                    image_cache.process_id(), fid)
        summary = _wait_for_summary(conv, fid)
        if summary:
            logger.info("[cache] HIT summary pid=%s file=%s",
                        image_cache.process_id(), fid)
    if summary:
        try:
            answer = _bedrock_answer(
                f"Document summary — {meta.get('filename', fid)}",
                summary,
                question,
            )
            return json.dumps({
                "file_id": fid,
                "filename": meta.get("filename"),
                "used_source": "summary",
                "model_used": _selected_model(),
                "answer": answer,
                "escalate_hint": (
                    "If this answer is incomplete, call "
                    f"request_document_text(file_id='{fid}') for full text, or "
                    "request_document_image(...) for visual details."
                ),
            })
        except Exception as exc:
            logger.exception("ask_document summary path failed for %s", fid)
            # fall through to text fallback

    # Summary unavailable — fall back to the cached full text.
    text = image_cache.get_text(conv, fid)
    if text:
        logger.info("[cache] HIT text pid=%s file=%s",
                    image_cache.process_id(), fid)
    else:
        logger.info("[cache] MISS text pid=%s file=%s",
                    image_cache.process_id(), fid)
        return json.dumps({
            "error": "Neither summary nor full text is available in the cache. "
                     "Re-run read_document_from_s3 with the S3 URI.",
            "file_id": fid,
        })
    try:
        answer = _bedrock_answer(
            f"Document full text — {meta.get('filename', fid)}",
            text[:_MAX_TEXT_CHARS],
            question,
        )
        return json.dumps({
            "file_id": fid,
            "filename": meta.get("filename"),
            "used_source": "full_text_fallback",
            "model_used": _selected_model(),
            "answer": answer,
        })
    except Exception as exc:
        logger.exception("ask_document text fallback failed for %s", fid)
        return json.dumps({"error": str(exc), "file_id": fid})


@tool
def request_document_text(file_id: str) -> str:
    """SENTINEL: return the full extracted text for a document loaded in this session.

    Call this only when `ask_document` returned an answer that indicates the
    summary is insufficient. Reads directly from the in-container LRU cache —
    no S3, no Bedrock call, no cost beyond the tokens you spend on the
    returned text.

    Args:
        file_id: Short file id (or prefix) of the document.

    Returns:
        The full extracted text, or an error if the file isn't loaded.
    """
    conv = image_cache.current_conversation()
    meta, available = _resolve_file(conv, file_id)
    if not meta:
        return json.dumps({
            "error": f"file_id '{file_id}' not found in this conversation",
            "available_files": available,
        })
    fid = meta["file_id"]
    text = image_cache.get_text(conv, fid)
    if not text:
        logger.info("[cache] MISS text pid=%s file=%s",
                    image_cache.process_id(), fid)
        return json.dumps({
            "error": "full text not cached — call read_document_from_s3 first",
            "file_id": fid,
        })
    logger.info("[cache] HIT text pid=%s file=%s",
                image_cache.process_id(), fid)
    return json.dumps({
        "file_id": fid,
        "filename": meta.get("filename"),
        "pages": meta.get("pages"),
        "text": text,
    })


@tool
def list_loaded_documents() -> str:
    """List documents currently loaded in this conversation's LRU cache.

    Each entry includes the file_id (used by ask_document / request_document_*),
    filename, page count, and s3_uri. Use this when the user refers to a
    document without giving an S3 URI or file id.
    """
    conv = image_cache.current_conversation()
    files = image_cache.list_files(conv)
    out = []
    for m in files:
        fid = m.get("file_id")
        out.append({
            "file_id": fid,
            "filename": m.get("filename"),
            "pages": m.get("pages"),
            "s3_uri": m.get("s3_uri"),
            "has_summary": bool(image_cache.get_summary(conv, fid)),
        })
    return json.dumps({"files": out, "count": len(out)})
