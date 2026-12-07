"""
Remote MCP transport for the Artifact MCP Server hosted on a second AgentCore Runtime.

Connects to the runtime's /invocations endpoint using SigV4-signed streamable-HTTP,
so the document agent can call artifact-generation tools (HTML/PDF/JSON/DOCX/PPTX)
hosted out-of-process.

Enabled when ARTIFACT_MCP_ARN is set in the environment. The AgentCore execution
role must allow bedrock-agentcore:InvokeAgentRuntime on that runtime ARN.
"""

import os
from datetime import timedelta

import boto3
import httpx
from botocore.auth import SigV4Auth
from botocore.awsrequest import AWSRequest
from mcp.client.streamable_http import streamablehttp_client
from strands.tools.mcp import MCPClient

_SERVICE = "bedrock-agentcore"
_REGION = os.environ.get("AGENTCORE_REGION", os.environ.get("AWS_REGION", "us-east-1"))
ARTIFACT_MCP_ARN = os.environ.get("ARTIFACT_MCP_ARN", "")

_creds = boto3.Session().get_credentials()


class _SigV4Auth(httpx.Auth):
    requires_request_body = True

    def auth_flow(self, request):
        skip = {"connection", "host", "content-length"}
        headers = {k: v for k, v in request.headers.items() if k.lower() not in skip}
        aws_req = AWSRequest(method=request.method, url=str(request.url),
                             data=request.content, headers=headers)
        SigV4Auth(_creds, _SERVICE, _REGION).add_auth(aws_req)
        request.headers.update(dict(aws_req.headers))
        yield request


def _mcp_url(arn: str) -> str:
    encoded = arn.replace(":", "%3A").replace("/", "%2F")
    return (f"https://{_SERVICE}.{_REGION}.amazonaws.com/runtimes/"
            f"{encoded}/invocations?qualifier=DEFAULT")


def _client_factory(headers=None, timeout=None, auth=None):
    return httpx.AsyncClient(headers=headers, timeout=timeout, auth=_SigV4Auth())


def build_artifact_mcp_client() -> MCPClient | None:
    """Return a Strands MCPClient for the remote artifact server, or None if not configured."""
    if not ARTIFACT_MCP_ARN:
        return None
    url = _mcp_url(ARTIFACT_MCP_ARN)

    def transport():
        return streamablehttp_client(
            url,
            headers={"Content-Type": "application/json"},
            timeout=timedelta(seconds=120),
            terminate_on_close=False,
            httpx_client_factory=_client_factory,
        )

    return MCPClient(transport)
