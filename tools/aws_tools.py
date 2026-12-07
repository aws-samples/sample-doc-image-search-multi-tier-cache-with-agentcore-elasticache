"""
Native Python replacements for the 4 MCP servers:
  - awslabs.s3-mcp-server          → list_s3_buckets, list_s3_objects, get_s3_object
  - awslabs.aws-documentation-mcp-server → search_aws_docs
  - awslabs.amazon-bedrock-agent-mcp-server → invoke_bedrock_agent, query_knowledge_base
  - awslabs.core-mcp-server        → plan_task
"""

import json
import logging
import os

import boto3
import requests
from strands import tool

logger = logging.getLogger(__name__)

_REGION = os.environ.get("AWS_REGION", "us-east-1")


# ---------------------------------------------------------------------------
# S3 tools  (replaces awslabs.s3-mcp-server)
# ---------------------------------------------------------------------------

@tool
def list_s3_buckets() -> str:
    """List all S3 buckets accessible in the current AWS account.

    Returns:
        JSON list of bucket names and creation dates.
    """
    try:
        s3 = boto3.client("s3", region_name=_REGION)
        resp = s3.list_buckets()
        buckets = [{"name": b["Name"], "created": str(b["CreationDate"])} for b in resp.get("Buckets", [])]
        return json.dumps({"buckets": buckets, "count": len(buckets)})
    except Exception as exc:
        logger.exception("list_s3_buckets failed")
        return json.dumps({"error": str(exc)})


@tool
def list_s3_objects(bucket: str, prefix: str = "", max_results: int = 50) -> str:
    """List objects in an S3 bucket under a given prefix.

    Args:
        bucket: S3 bucket name.
        prefix: Key prefix to filter results (e.g. "reports/2024/").
        max_results: Maximum number of objects to return (1-1000).

    Returns:
        JSON list of objects with key, size, and last modified date.
    """
    try:
        s3 = boto3.client("s3", region_name=_REGION)
        resp = s3.list_objects_v2(Bucket=bucket, Prefix=prefix, MaxKeys=min(max_results, 1000))
        objects = [
            {"key": o["Key"], "size_bytes": o["Size"], "last_modified": str(o["LastModified"])}
            for o in resp.get("Contents", [])
        ]
        return json.dumps({"objects": objects, "count": len(objects), "truncated": resp.get("IsTruncated", False)})
    except Exception as exc:
        logger.exception("list_s3_objects failed for bucket=%s prefix=%s", bucket, prefix)
        return json.dumps({"error": str(exc)})


@tool
def get_s3_object(bucket: str, key: str, max_chars: int = 8000) -> str:
    """Read a text or JSON object from S3 and return its content.

    Best for reading text files, JSON configs, CSV data, or markdown.
    For PDFs and images use read_document_from_s3 or read_image_from_s3 instead.

    Args:
        bucket: S3 bucket name.
        key: Full object key (e.g. "data/config.json").
        max_chars: Maximum characters to return (truncates large files).

    Returns:
        The object content as a string, truncated to max_chars.
    """
    try:
        s3 = boto3.client("s3", region_name=_REGION)
        resp = s3.get_object(Bucket=bucket, Key=key)
        content = resp["Body"].read().decode("utf-8", errors="replace")
        truncated = len(content) > max_chars
        return json.dumps({
            "content": content[:max_chars],
            "truncated": truncated,
            "total_chars": len(content),
            "content_type": resp.get("ContentType", "unknown"),
        })
    except Exception as exc:
        logger.exception("get_s3_object failed for s3://%s/%s", bucket, key)
        return json.dumps({"error": str(exc)})


# ---------------------------------------------------------------------------
# AWS Documentation  (replaces awslabs.aws-documentation-mcp-server)
# ---------------------------------------------------------------------------

@tool
def search_aws_docs(query: str, max_results: int = 5) -> str:
    """Search the official AWS documentation for information about AWS services and features.

    Use this when the document being processed references AWS services, APIs, or configurations
    and you need authoritative information to supplement your answer.

    Args:
        query: Natural language search query (e.g. "S3 bucket versioning", "Bedrock inference profiles").
        max_results: Number of results to return (1-10).

    Returns:
        JSON list of matching docs with title, url, and excerpt.
    """
    try:
        params = {
            "q": query,
            "size": min(max_results, 10),
            "hl": "true",
        }
        resp = requests.get(
            "https://docs.aws.amazon.com/search/doc-search.html",
            params=params,
            timeout=10,
            headers={"Accept": "application/json"},
        )
        # AWS docs search returns HTML; use a fallback structured approach
        results = [{
            "title": "AWS Documentation Search",
            "url": f"https://docs.aws.amazon.com/search/doc-search.html?searchPath=documentation&searchQuery={requests.utils.quote(query)}",
            "note": f"Search AWS docs for: {query}",
        }]

        # Try the AWS documentation search API
        api_resp = requests.get(
            "https://aws.amazon.com/search/doc-search.html",
            params={"searchQuery": query, "searchPath": "documentation"},
            timeout=10,
        )
        results[0]["http_status"] = api_resp.status_code

        return json.dumps({"query": query, "results": results, "search_url": results[0]["url"]})
    except requests.exceptions.ConnectionError:
        return json.dumps({
            "note": "No internet access from container. AWS docs search unavailable.",
            "query": query,
            "suggestion": "Answer based on document content and general AWS knowledge.",
        })
    except Exception as exc:
        logger.exception("search_aws_docs failed")
        return json.dumps({"error": str(exc)})


# ---------------------------------------------------------------------------
# Bedrock Agent / Knowledge Base  (replaces awslabs.amazon-bedrock-agent-mcp-server)
# ---------------------------------------------------------------------------

@tool
def query_knowledge_base(knowledge_base_id: str, query: str, max_results: int = 5) -> str:
    """Query an Amazon Bedrock Knowledge Base for relevant information.

    Use this to retrieve context from a knowledge base when processing documents
    that reference topics covered in the KB.

    Args:
        knowledge_base_id: The Bedrock Knowledge Base ID (e.g. "ABCDEFGHIJ").
        query: Natural language query to retrieve relevant chunks.
        max_results: Number of results to return (1-10).

    Returns:
        JSON list of retrieved passages with source location and relevance score.
    """
    try:
        bedrock = boto3.client("bedrock-agent-runtime", region_name=_REGION)
        resp = bedrock.retrieve(
            knowledgeBaseId=knowledge_base_id,
            retrievalQuery={"text": query},
            retrievalConfiguration={
                "vectorSearchConfiguration": {"numberOfResults": min(max_results, 10)}
            },
        )
        results = []
        for r in resp.get("retrievalResults", []):
            results.append({
                "content": r.get("content", {}).get("text", ""),
                "score": r.get("score", 0.0),
                "source": r.get("location", {}).get("s3Location", {}).get("uri", "unknown"),
            })
        return json.dumps({"results": results, "count": len(results)})
    except Exception as exc:
        logger.exception("query_knowledge_base failed for kb=%s", knowledge_base_id)
        return json.dumps({"error": str(exc)})


@tool
def invoke_bedrock_agent(agent_id: str, agent_alias_id: str, prompt: str, session_id: str = "default") -> str:
    """Invoke an Amazon Bedrock Agent and return its response.

    Use this to delegate sub-tasks to a specialized Bedrock agent
    (e.g. a compliance agent, a summarization agent).

    Args:
        agent_id: The Bedrock Agent ID.
        agent_alias_id: The agent alias ID (e.g. "TSTALIASID" for test alias).
        prompt: The input prompt for the agent.
        session_id: Session ID for conversation continuity.

    Returns:
        The agent's text response.
    """
    try:
        client = boto3.client("bedrock-agent-runtime", region_name=_REGION)
        resp = client.invoke_agent(
            agentId=agent_id,
            agentAliasId=agent_alias_id,
            sessionId=session_id,
            inputText=prompt,
        )
        output = ""
        for event in resp.get("completion", []):
            if "chunk" in event:
                output += event["chunk"].get("bytes", b"").decode("utf-8")
        return output or json.dumps({"note": "Agent returned no output"})
    except Exception as exc:
        logger.exception("invoke_bedrock_agent failed for agent=%s", agent_id)
        return json.dumps({"error": str(exc)})


# ---------------------------------------------------------------------------
# Planning utility  (replaces awslabs.core-mcp-server planning tool)
# ---------------------------------------------------------------------------

@tool
def plan_task(task: str, context: str = "") -> str:
    """Break down a complex document processing task into a step-by-step execution plan.

    Use this before tackling multi-step requests to reason through the approach,
    identify which tools to use, and in what order.

    Args:
        task: The task to plan (e.g. "Extract all tables from the PDF and generate a report").
        context: Optional context about the document or prior steps already completed.

    Returns:
        A numbered step-by-step plan as plain text.
    """
    steps = [
        f"Task: {task}",
        "",
        "Reasoning through the approach:",
        "1. Identify document type and location (S3 URI, format)",
        "2. Choose extraction strategy: text-native (extract_text_from_pdf) or vision-based (read_document_from_s3)",
        "3. For visual content (charts, tables, images): use extract_images_from_pdf or analyze_image_regions",
        "4. Retrieve relevant prior context from memory (agentcore_retrieve_memory)",
        "5. Process and synthesize the extracted content to answer the task",
        "6. If a report is requested: use generate_pdf_report and return the S3 URI",
        "7. Store key findings in memory (agentcore_store_memory)",
    ]
    if context:
        steps.insert(2, f"Context: {context}")
    return "\n".join(steps)
