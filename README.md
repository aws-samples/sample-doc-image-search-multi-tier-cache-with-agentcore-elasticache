# Multi-tier document & image cache agent — Amazon Bedrock AgentCore + Amazon ElastiCache

A deployable reference implementation of a conversational document agent that
extracts each document once and answers follow-up turns from a multi-tiered cache
in Amazon ElastiCache, sending only the specific page images a question needs to
the foundation model.

The accompanying blog post (`docs/BLOG_MULTI_TIER.html`) explains the pattern in
detail, including measured latency numbers and the architecture diagram
(`docs/multi-tier-architecture.drawio`).

## What it does

- **Turn 1 (once per file):** extracts text with local libraries (no model call),
  pre-renders each page to a PNG, answers the question, and generates a compact
  summary with a per-page image inventory in the background.
- **Turn 2+:** answers from the cached summary, escalating to cached full text or
  to selected page images only when the question requires it.
- **Selective image retrieval:** a "what's on page 3" question sends one page
  image to the model, not the whole document.
- **Durability:** cache tiers live in Amazon ElastiCache (shared across sessions
  and microVMs); a cache-key manifest is stored in Amazon Bedrock AgentCore Memory.

## Architecture

```
User → Streamlit → AgentCore Runtime (Strands agent, Bedrock models)
                        │  read/write per-tier keys
                        ▼
              Amazon ElastiCache  (file:{id}:text | :summary | :page:{n}:png | :page:{n}:vision:{qh})
                        ▲                         ▲
                   Amazon S3                 Amazon Bedrock
```

See `docs/multi-tier-architecture.drawio` for the full AWS-component diagram.

## Repository layout

```
app.py                 AgentCore HTTP entrypoint (POST /invocations, GET /ping)
agent.py               Strands agent factory + system prompt
image_cache.py         Cache backend (Redis with in-process fallback) + tiers
tools/                 Agent tools
  extract_utils.py       library-only text/OCR/Office extraction (no model)
  document_tools.py      read_document_from_s3, extract_text_from_pdf
  summary_tools.py       ask_document, request_document_text (turn-2 tools)
  image_tools.py         request_document_image (selective, cache-backed)
  agentcore_memory.py    memory + cache-key manifest
  ...                    charts, media, pdf generation, aws helpers
mcp_manager.py         optional MCP client wiring
remote_mcp.py          SigV4 client for a remote Artifact MCP runtime (optional)
session.py             per-session message persistence in S3
Dockerfile             ARM64 container image
template.yaml          CloudFormation: runtime, ElastiCache, VPC, endpoints
deploy.py              package + create/update the stack
cleanup.py             delete the stack (stop all charges)
streamlit_app.py       demo chat UI with per-turn cache badges
agent_backend.py       UI helpers: stack discovery + CloudWatch log parsing
docs/                  blog post (md + html) and architecture diagram
```

## Prerequisites

- An AWS account with access to Amazon Bedrock foundation models in your Region.
- AWS credentials with permission to create the stack's resources
  (CloudFormation, S3, ECR, CodeBuild, IAM, ElastiCache, EC2/VPC, Bedrock
  AgentCore).
- Python 3.12+ with `boto3` for the deploy scripts.
- Docker is **not** required locally — the image is built in AWS CodeBuild.

## Deploy

For a complete step-by-step guide — prerequisites, IAM, Region and Availability
Zone selection, verification, troubleshooting, and teardown — see
[DEPLOYMENT.md](DEPLOYMENT.md). Quick start:

```bash
pip install boto3
python deploy.py                 # with Amazon ElastiCache (default)
# or, without the cache/VPC (public runtime, for a quick trial):
python deploy.py --no-redis
```

The stack builds the ARM64 image with CodeBuild and provisions the runtime. With
Redis enabled it also creates a VPC, an ElastiCache cluster, and the VPC endpoints
the runtime needs. Wait for completion:

```bash
aws cloudformation wait stack-create-complete --stack-name multi-tier-cache-agent
```

### Availability zones

AgentCore Runtime supports only specific Availability Zones. The template pins the
private subnets via `AgentSubnetAZA` / `AgentSubnetAZB` (defaults `us-east-1a` and
`us-east-1c`). If you deploy in another Region, set these to two AgentCore-supported
zones or the runtime update will fail.

## Run the demo UI

```bash
pip install streamlit boto3
STACK=multi-tier-cache-agent streamlit run streamlit_app.py
```

The UI discovers the deployed runtime from the stack outputs. Upload a PDF, ask a
question, then ask a follow-up and watch the per-turn cache badge.

## Clean up

Amazon ElastiCache and the interface VPC endpoints bill hourly. Remove them when
you are done:

```bash
python cleanup.py                  # delete the stack
python cleanup.py --delete-buckets # also remove the S3 buckets and their contents
```

## Configuration

All settings have defaults; see `.env.example`. Key runtime environment variables
(set by the stack in the container):

| Variable | Purpose |
|---|---|
| `IMAGE_CACHE_BACKEND` | `redis` or `lru` |
| `REDIS_ENDPOINT` / `REDIS_PORT` / `REDIS_TLS` | ElastiCache connection |
| `IMAGE_CACHE_TTL_SECONDS` | cache entry TTL |
| `BEDROCK_MODEL_ID` | answering model |
| `SUMMARY_MODEL_ID` | turn-1 background summary model |
| `AGENTCORE_MEMORY_ID` | AgentCore Memory resource id |

## Notes

- Extraction on turn 1 uses local libraries only (PyPDF, Tesseract OCR,
  python-docx/pptx, openpyxl). A vision model is called only behind the image
  sentinel on later turns.
- The code samples are a reference pattern. Review security, error handling, and
  scaling for your environment before production use.
