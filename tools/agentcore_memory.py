"""
AgentCore Memory tools for long-term semantic memory.

Uses Amazon Bedrock AgentCore Memory API (bedrock-agentcore-runtime) to store
and retrieve facts, findings, and user preferences across sessions.

Required env vars:
  AGENTCORE_MEMORY_ID  — the AgentCore Memory resource ID
  AGENTCORE_REGION     — region for AgentCore (defaults to AWS_REGION)
"""

import json
import logging
import os
from datetime import datetime, timezone

import boto3
from strands import tool

logger = logging.getLogger(__name__)

_MEMORY_ID = os.environ.get("AGENTCORE_MEMORY_ID", "")
_REGION = os.environ.get("AGENTCORE_REGION", os.environ.get("AWS_REGION", "us-east-1"))


def _client():
    return boto3.client("bedrock-agentcore", region_name=_REGION)


@tool
def agentcore_store_memory(
    content: str,
    actor_id: str,
    namespace: str = "documents",
    session_id: str = "global",
) -> str:
    """Store a fact or finding in AgentCore long-term memory.

    Use this after processing a document to save key findings, extracted facts,
    user preferences, or any information that should persist across sessions.

    Args:
        content: The information to store (e.g. "Contract #A-2024 expires 2025-12-31").
        actor_id: The user or entity ID this memory belongs to (e.g. user_id).
        namespace: Logical category: 'documents', 'user_prefs', or 'findings'.
        session_id: Session scope for the memory event.

    Returns:
        JSON string: {"status": "stored", "memory_id": "..."} or {"error": "..."}
    """
    if not _MEMORY_ID:
        return json.dumps({"warning": "AGENTCORE_MEMORY_ID not configured — memory not stored", "content_preview": content[:80]})
    try:
        c = _client()
        resp = c.create_event(
            memoryId=_MEMORY_ID,
            actorId=actor_id,
            sessionId=session_id,
            eventTimestamp=datetime.now(timezone.utc),
            payload=[
                {
                    "conversational": {
                        "role": "USER",
                        "content": {"text": f"[{namespace}] {content}"},
                    }
                }
            ],
        )
        event_id = resp.get("eventId", "unknown")
        logger.info("Memory stored: actor=%s event=%s", actor_id, event_id)
        return json.dumps({"status": "stored", "event_id": event_id, "namespace": namespace})
    except Exception as exc:
        logger.exception("agentcore_store_memory failed")
        return json.dumps({"error": str(exc)})


def store_cache_manifest(conversation_id: str, user_id: str, manifest: dict) -> None:
    """Persist a file's Redis cache-key manifest to AgentCore Memory.

    This is a non-tool helper called after a document is registered in the cache.
    It records which cache keys hold that file's tiers (text, summary, pages,
    pdf) so that after a microVM is recycled — losing the in-process LRU — a new
    session can learn the keys from memory and read the tiers straight from the
    durable Redis cache instead of re-extracting the document.

    Args:
        conversation_id: session/conversation scope.
        user_id: actor scope for the memory event.
        manifest: {"file_id","filename","s3_uri","pages","keys":{...}} record.
    """
    if not _MEMORY_ID:
        return
    try:
        c = _client()
        c.create_event(
            memoryId=_MEMORY_ID,
            actorId=user_id or "default",
            sessionId=conversation_id or "global",
            eventTimestamp=datetime.now(timezone.utc),
            payload=[{
                "conversational": {
                    "role": "USER",
                    "content": {"text": "[cache_manifest] " + json.dumps(manifest)},
                }
            }],
        )
        logger.info("Cache manifest stored: file=%s keys=%d",
                    manifest.get("file_id"), len(manifest.get("keys", {})))
    except Exception:
        logger.debug("store_cache_manifest failed", exc_info=True)


@tool
def agentcore_retrieve_memory(
    query: str,
    actor_id: str,
    namespace: str = "documents",
    max_results: int = 5,
) -> str:
    """Retrieve relevant memories from AgentCore long-term memory.

    Call this at the start of a session or before answering questions that may
    benefit from prior context (previous documents processed, user preferences, etc.).

    Args:
        query: Natural language search query (e.g. "contract expiry dates for user").
        actor_id: The user or entity ID to scope the retrieval.
        namespace: Filter to a specific category: 'documents', 'user_prefs', 'findings'.
        max_results: Maximum number of memory records to return (1–20).

    Returns:
        JSON string: {"memories": [{"content": "...", "score": 0.9}, ...]}
        or {"error": "..."} on failure.
    """
    if not _MEMORY_ID:
        return json.dumps({"warning": "AGENTCORE_MEMORY_ID not configured — no memories available"})
    try:
        c = _client()
        resp = c.retrieve_memory_records(
            memoryId=_MEMORY_ID,
            namespace=namespace,
            searchCriteria={
                "searchQuery": query,
                "topK": min(max_results, 20),
            },
            maxResults=min(max_results, 20),
        )
        records = resp.get("memoryRecords", [])
        memories = [
            {
                "content": r.get("content", {}).get("text", ""),
                "score": r.get("score", 0.0),
                "memory_record_id": r.get("memoryRecordId", ""),
            }
            for r in records
        ]
        logger.info("Memory retrieved: %d records for actor=%s query='%s'", len(memories), actor_id, query[:60])
        return json.dumps({"memories": memories, "count": len(memories)})
    except Exception as exc:
        logger.exception("agentcore_retrieve_memory failed")
        return json.dumps({"error": str(exc)})
