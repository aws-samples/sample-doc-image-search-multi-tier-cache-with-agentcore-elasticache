"""
MCP Client Manager for the document processing agent.

Manages four AWS Labs MCP servers:
  - awslabs.amazon-bedrock-agent-mcp-server  (AgentCore / Bedrock Agents operations)
  - awslabs.aws-documentation-mcp-server     (AWS docs retrieval)
  - awslabs.s3-mcp-server                    (S3 read/write via MCP)
  - awslabs.core-mcp-server                  (planning, tool selection utilities)

The ExitStack is entered once at FastAPI startup (lifespan) and exited at shutdown.
All MCP processes run as stdio sub-processes launched via `uvx`.
"""

import logging
import os
from contextlib import ExitStack
from typing import Any

from mcp import StdioServerParameters, stdio_client
from strands.tools.mcp import MCPClient

from remote_mcp import build_artifact_mcp_client

logger = logging.getLogger(__name__)

# Maps logical name -> pre-installed binary name (set by uv tool install at build time).
# The binary is called directly (not via uvx) since it's already in /usr/local/bin.
_MCP_SERVERS = {
    "aws-docs": "awslabs.aws-documentation-mcp-server",
}


class MCPClientManager:
    def __init__(self):
        self._clients: dict[str, MCPClient] = {}
        self._stack = ExitStack()
        self._tools: list[Any] = []

    def initialize_clients(self) -> None:
        for name, binary in _MCP_SERVERS.items():
            try:
                client = MCPClient(
                    lambda cmd=binary: stdio_client(
                        StdioServerParameters(
                            command=cmd,   # call the pre-installed binary directly
                            args=[],
                            env=os.environ.copy(),
                        )
                    )
                )
                self._clients[name] = client
                logger.info("MCP client registered: %s (%s)", name, binary)
            except Exception:
                logger.exception("Failed to register MCP client: %s", name)

        # Remote artifact MCP server (second AgentCore runtime), if configured.
        try:
            artifact_client = build_artifact_mcp_client()
            if artifact_client is not None:
                self._clients["artifact-mcp"] = artifact_client
                logger.info("MCP client registered: artifact-mcp (remote AgentCore runtime)")
            else:
                logger.info("ARTIFACT_MCP_ARN not set — remote artifact MCP disabled")
        except Exception:
            logger.exception("Failed to register remote artifact MCP client")

    def enter_all_contexts(self) -> None:
        all_tools: list[Any] = []
        for name, client in self._clients.items():
            try:
                self._stack.enter_context(client)
                tools = client.list_tools_sync()
                all_tools.extend(tools)
                logger.info("MCP client active: %s — %d tools loaded", name, len(tools))
            except Exception:
                logger.exception("Failed to activate MCP client: %s", name)
        self._tools = all_tools
        logger.info("Total MCP tools available: %d", len(self._tools))

    def exit_all_contexts(self) -> None:
        self._stack.close()
        logger.info("All MCP client contexts closed")

    def get_all_tools(self) -> list[Any]:
        return list(self._tools)


mcp_manager = MCPClientManager()
