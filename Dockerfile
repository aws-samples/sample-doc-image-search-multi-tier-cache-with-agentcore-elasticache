FROM public.ecr.aws/docker/library/python:3.13-slim

WORKDIR /app

# System deps:
#   libmediainfo    media metadata (pymediainfo: GPS/duration/codec from MP4/MOV)
#   tesseract-ocr   OCR engine for scanned PDFs and images (pytesseract binding)
# PDF rasterization is handled by pypdfium2, which bundles its own PDFium binary
# and needs no system package.
# NOTE: LibreOffice is intentionally NOT installed (keeps the image small).
# Legacy binary Office formats (.doc/.ppt/.xls) and ODF/RTF are unsupported;
# modern .docx/.pptx/.xlsx are handled by pure-Python libraries.
RUN apt-get update && apt-get install -y \
    git \
    curl \
    libmediainfo0v5 \
    tesseract-ocr \
    && rm -rf /var/lib/apt/lists/*

# uv is required so uvx can launch MCP servers at runtime.
# Place uv tool binaries in /usr/local/bin so they are accessible to all users (including appuser).
ENV UV_TOOL_BIN_DIR=/usr/local/bin
ENV UV_TOOL_DIR=/opt/uv-tools
RUN pip install --no-cache-dir uv

# Pre-install the AWS Documentation MCP server at build time (42 pure-Python packages).
# Other MCP servers excluded:
#   awslabs-core-mcp-server          — depends on asyncmy which requires gcc (C extension)
#   awslabs-amazon-bedrock-agentcore-mcp-server — 300+ deps (faiss, numpy, scipy, polars)
# Their functionality is fully covered by native Python tools in tools/aws_tools.py.
RUN uv tool install awslabs-aws-documentation-mcp-server

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Non-root user for container security
RUN useradd -m appuser
USER appuser

# AgentCore Runtime requires port 8080
EXPOSE 8080

# Single worker: MCP server ExitStack lifecycle is process-global
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8080", "--workers", "1"]
