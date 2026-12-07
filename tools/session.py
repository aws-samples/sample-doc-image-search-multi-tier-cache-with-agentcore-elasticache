"""
AgentCore Memory — short-term session state.

Replaces the S3-backed session store. Uses AgentCore Memory Events API to persist
agent.messages (conversation history) within a session via create_event / list_events.

Each Strands message is stored as a single AgentCore event with role USER or ASSISTANT.
On restore, events are fetched ordered by timestamp and reconstructed into agent.messages.

Required env vars:
  AGENTCORE_MEMORY_ID  — AgentCore Memory resource ID
  AGENTCORE_REGION     — region (defaults to AWS_REGION)

Fallback: if AGENTCORE_MEMORY_ID is not set, session state is held in-process only
(single request, no persistence — same behaviour as before).
"""

import json
import logging
import os
from datetime import datetime, timezone
from typing import Optional

import boto3
from botocore.exceptions import ClientError

logger = logging.getLogger(__name__)

_MEMORY_ID = os.environ.get("AGENTCORE_MEMORY_ID", "")
_REGION = os.environ.get("AGENTCORE_REGION", os.environ.get("AWS_REGION", "us-east-1"))
_ACTOR_ID = "agent-session"  # fixed actor for session events (vs user actor for LTM)


def _client():
    return boto3.client("bedrock-agentcore", region_name=_REGION)


def get_session(session_id: str) -> Optional[tuple[list, str]]:
    """Restore conversation history from AgentCore Memory for a session.

    Returns (messages, user_id) or None if no prior events found.
    """
    if not _MEMORY_ID:
        return None
    try:
        c = _client()
        resp = c.list_events(
            memoryId=_MEMORY_ID,
            sessionId=session_id,
            actorId=_ACTOR_ID,
            includePayloads=True,
            maxResults=100,
        )
        events = resp.get("events", [])
        if not events:
            return None

        # Sort by eventTimestamp ascending to reconstruct conversation order
        events.sort(key=lambda e: e.get("eventTimestamp", ""))

        messages = []
        user_id = "default"

        for event in events:
            for item in event.get("payload", []):
                conv = item.get("conversational", {})
                role = conv.get("role", "")
                text = conv.get("content", {}).get("text", "")
                if not text:
                    continue

                # Extract user_id stored in metadata prefix if present
                if role == "USER" and text.startswith("__meta__"):
                    try:
                        meta = json.loads(text[len("__meta__"):])
                        user_id = meta.get("user_id", user_id)
                    except Exception:
                        pass
                    continue

                # Map AgentCore roles to Strands message format
                if role == "USER":
                    messages.append({"role": "user", "content": [{"text": text}]})
                elif role == "ASSISTANT":
                    messages.append({"role": "assistant", "content": [{"text": text}]})

        logger.info("Session restored: session=%s messages=%d user_id=%s", session_id, len(messages), user_id)
        return (messages, user_id) if messages else None

    except ClientError as e:
        logger.warning("get_session failed for %s: %s", session_id, e)
        return None
    except Exception:
        logger.exception("get_session unexpected error for %s", session_id)
        return None


def put_session(session_id: str, messages: list, user_id: str) -> None:
    """Persist conversation history to AgentCore Memory as session events.

    Each message pair (user + assistant) is stored as a single event with two
    conversational payload items. Metadata (user_id) is stored as a leading USER event.
    """
    if not _MEMORY_ID:
        logger.debug("AGENTCORE_MEMORY_ID not set — session not persisted")
        return
    try:
        c = _client()

        # Store metadata event (user_id) so it can be retrieved on restore
        c.create_event(
            memoryId=_MEMORY_ID,
            actorId=_ACTOR_ID,
            sessionId=session_id,
            eventTimestamp=datetime.now(timezone.utc),
            payload=[{
                "conversational": {
                    "role": "USER",
                    "content": {"text": f"__meta__{json.dumps({'user_id': user_id})}"},
                }
            }],
        )

        # Store each message as an individual event
        for msg in messages:
            role = msg.get("role", "")
            content_blocks = msg.get("content", [])
            text = " ".join(
                b.get("text", "") for b in content_blocks if isinstance(b, dict) and "text" in b
            ).strip()
            if not text:
                continue

            agentcore_role = "USER" if role == "user" else "ASSISTANT"
            c.create_event(
                memoryId=_MEMORY_ID,
                actorId=_ACTOR_ID,
                sessionId=session_id,
                eventTimestamp=datetime.now(timezone.utc),
                payload=[{
                    "conversational": {
                        "role": agentcore_role,
                        "content": {"text": text},
                    }
                }],
            )

        logger.info("Session persisted: session=%s messages=%d", session_id, len(messages))

    except Exception:
        logger.exception("put_session failed for %s", session_id)
