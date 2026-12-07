"""
AgentCore Runtime invocation endpoint for the document processing agent.

Implements the Amazon Bedrock AgentCore Runtime HTTP protocol contract:
  POST /invocations   — primary agent interaction (JSON body, JSON or SSE response)
  GET  /ping          — container health check

Container requirements enforced by AgentCore Runtime:
  Host      0.0.0.0
  Port      8080
  Platform  ARM64

The runtime session id is delivered in the request header
`X-Amzn-Bedrock-AgentCore-Runtime-Session-Id`. Session state (messages + user_id)
is persisted to AgentCore Memory between calls so the container stays stateless
and any replica can resume any session.

Request body (application/json):
  {
    "prompt":   "<instruction>",       # required
    "s3_uri":   "s3://bucket/key",      # optional document to process
    "user_id":  "<user>",              # optional, defaults to "default"
    "stream":   false                   # optional, true -> SSE response
  }

Required env vars:
  AGENTCORE_MEMORY_ID    — AgentCore Memory resource ID (optional; in-process if unset)
  BEDROCK_MODEL_ID       — Bedrock inference profile (default: us.anthropic.claude-sonnet-5)
  AWS_REGION             — AWS region (default: us-east-1)
  AGENTCORE_REGION       — AgentCore region (defaults to AWS_REGION)
"""

import json
import logging
from contextlib import asynccontextmanager

from dotenv import load_dotenv
from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel

import image_cache
from agent import build_agent
from mcp_manager import mcp_manager
from session import get_session, put_session

load_dotenv()

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

# Header AgentCore Runtime uses to propagate the session id to the container.
SESSION_HEADER = "X-Amzn-Bedrock-AgentCore-Runtime-Session-Id"
DEFAULT_SESSION = "default-session"


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Starting MCP servers (pre-installed in image)...")
    mcp_manager.initialize_clients()
    mcp_manager.enter_all_contexts()
    logger.info("Agent ready — %d MCP tools loaded", len(mcp_manager.get_all_tools()))
    yield
    mcp_manager.exit_all_contexts()


app = FastAPI(
    title="Document Processing Agent",
    description="AgentCore Runtime agent — PDF/image extraction, analysis, and report generation.",
    version="2.0.0",
    lifespan=lifespan,
)


class InvokeRequest(BaseModel):
    prompt: str
    s3_uri: str | None = None    # optional S3 document URI prepended to prompt
    user_id: str = "default"
    stream: bool = False
    model_id: str | None = None  # optional per-request model override (e.g. UI selector)


def _effective_prompt(req: InvokeRequest) -> str:
    if req.s3_uri:
        return f"[Document S3 URI: {req.s3_uri}]\n\n{req.prompt}"
    return req.prompt


def _resolve_session_id(header_value: str | None) -> str:
    return header_value if header_value else DEFAULT_SESSION


@app.post("/invocations")
async def invocations(
    request: Request,
    session_header: str | None = Header(default=None, alias=SESSION_HEADER),
):
    """Primary AgentCore invocation endpoint.

    Returns a JSON response by default, or an SSE stream when the request body
    sets `"stream": true`.
    """
    try:
        body = await request.json()
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid JSON body: {exc}") from exc

    try:
        req = InvokeRequest(**body)
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"Invalid request: {exc}") from exc

    session_id = _resolve_session_id(session_header)

    if req.stream:
        return await _stream_response(session_id, req)
    return await _json_response(session_id, req)


async def _json_response(session_id: str, req: InvokeRequest) -> JSONResponse:
    """Synchronous invocation — returns the full agent response as JSON."""
    try:
        session = get_session(session_id)
        messages, user_id = session if session else ([], req.user_id)
        image_cache.set_request_context(session_id, user_id, req.model_id)
        agent = build_agent(messages, user_id,
                            mcp_tools=mcp_manager.get_all_tools(),
                            model_id=req.model_id)
        result = await agent.invoke_async(_effective_prompt(req))
        put_session(session_id, agent.messages, user_id)
        return JSONResponse(
            {"response": str(result), "session_id": session_id, "status": "success"}
        )
    except Exception as exc:
        logger.exception("invocation failed for session %s", session_id)
        raise HTTPException(status_code=500, detail=str(exc)) from exc


async def _stream_response(session_id: str, req: InvokeRequest) -> StreamingResponse:
    """Streaming invocation — yields SSE `data:` frames as tokens are generated."""

    async def _sse():
        try:
            session = get_session(session_id)
            messages, user_id = session if session else ([], req.user_id)
            image_cache.set_request_context(session_id, user_id, req.model_id)
            agent = build_agent(messages, user_id,
                                mcp_tools=mcp_manager.get_all_tools(),
                                model_id=req.model_id)
            async for chunk in agent.stream_async(_effective_prompt(req)):
                if "data" in chunk:
                    yield f"data: {json.dumps({'event': chunk['data']})}\n\n"
            put_session(session_id, agent.messages, user_id)
            yield f"data: {json.dumps({'event': '', 'status': 'complete'})}\n\n"
        except Exception as exc:
            logger.exception("streaming invocation failed for session %s", session_id)
            yield f"data: {json.dumps({'error': str(exc)})}\n\n"

    return StreamingResponse(_sse(), media_type="text/event-stream")


@app.get("/ping")
def ping():
    """Container health check — required by AgentCore Runtime."""
    return {"status": "healthy"}
