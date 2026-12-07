"""
Image tools: read standalone images from S3, extract and rasterize PDF page images,
and analyze specific spatial regions of an image using Bedrock vision.
"""

import base64
import io
import json
import logging
import os
from urllib.parse import urlparse

import boto3
import pypdfium2 as pdfium  # PDF rasterization (permissive-licensed, no system dep)
from botocore.config import Config
from PIL import Image
from strands import tool

import image_cache

logger = logging.getLogger(__name__)

# Long read timeout: vision analysis on large images / many pages can exceed
# the default botocore 60s read_timeout.
_BOTO_CONFIG = Config(read_timeout=600, connect_timeout=15, retries={"max_attempts": 2})

_BEDROCK = boto3.client(
    "bedrock-runtime",
    region_name=os.environ.get("AWS_REGION", "us-east-1"),
    config=_BOTO_CONFIG,
)
_S3 = boto3.client("s3", region_name=os.environ.get("AWS_REGION", "us-east-1"))
_MODEL_ID = os.environ.get("BEDROCK_MODEL_ID", "anthropic.claude-sonnet-5")

_RASTER_DPI = 150  # balance quality vs payload size for PDF page rasterization
_MAX_PAGES = int(os.environ.get("MAX_PDF_PAGES", "30"))


def _parse_s3_uri(s3_uri: str) -> tuple[str, str]:
    p = urlparse(s3_uri)
    return p.netloc, p.path.lstrip("/")


def _parse_pages(page_range: str, total: int) -> list[int]:
    """Parse a page spec into 0-based indices, capped at total and _MAX_PAGES.

    Accepts: "all", "3", "1-5", "6,9", "2,4-6". Whitespace tolerant. Invalid or
    out-of-range pages are dropped. Returns a sorted, de-duplicated list.
    """
    spec = (page_range or "").strip().lower()
    if not spec or spec == "all":
        return list(range(min(total, _MAX_PAGES)))
    idxs: set[int] = set()
    for part in spec.replace(" ", "").split(","):
        if not part:
            continue
        if "-" in part:
            try:
                a, b = part.split("-", 1)
                for n in range(int(a), int(b) + 1):
                    if 1 <= n <= total:
                        idxs.add(n - 1)
            except ValueError:
                continue
        else:
            try:
                n = int(part)
                if 1 <= n <= total:
                    idxs.add(n - 1)
            except ValueError:
                continue
    return sorted(idxs)[:_MAX_PAGES]


def _download_bytes(bucket: str, key: str) -> bytes:
    return _S3.get_object(Bucket=bucket, Key=key)["Body"].read()


def _vision_call(b64_png: str, prompt: str) -> str:
    """Analyze a PNG image with Bedrock via the Converse API.

    Accepts a base64-encoded PNG (as produced by callers) and decodes it to raw
    bytes for the Converse API, which is model-agnostic and works with Sonnet 5.
    """
    png_bytes = base64.b64decode(b64_png)
    resp = _BEDROCK.converse(
        modelId=_MODEL_ID,
        messages=[{
            "role": "user",
            "content": [
                {"image": {"format": "png", "source": {"bytes": png_bytes}}},
                {"text": prompt},
            ],
        }],
        inferenceConfig={"maxTokens": 4096},
    )
    parts = resp["output"]["message"]["content"]
    return "".join(p.get("text", "") for p in parts)


@tool
def read_image_from_s3(
    s3_uri: str,
    question: str = "Describe this image in full detail. Note all text, objects, colors, spatial relationships, and any data presented.",
) -> str:
    """Read an image file from S3 and analyze it with Amazon Bedrock vision.

    Args:
        s3_uri: S3 URI of the image (PNG, JPEG, TIFF, BMP, GIF, WEBP).
        question: What to ask the vision model about the image.

    Returns:
        Detailed description or answer from the vision model.
    """
    try:
        bucket, key = _parse_s3_uri(s3_uri)
        img_bytes = _download_bytes(bucket, key)
        conv = image_cache.current_conversation()
        file_id = image_cache.sha16(img_bytes)

        def _vision():
            img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
            buf = io.BytesIO()
            img.save(buf, format="PNG")
            return _vision_call(base64.b64encode(buf.getvalue()).decode("utf-8"), question)

        # Cache the vision result by (image content, question).
        return image_cache.get_or_vision(conv, file_id, "page:full", question, _vision)
    except Exception as exc:
        logger.exception("read_image_from_s3 failed for %s", s3_uri)
        return json.dumps({"error": str(exc)})


@tool
def extract_images_from_pdf(s3_uri: str, page_range: str = "all") -> str:
    """Rasterize PDF pages from S3 to images and describe each one using Bedrock vision.

    Each page is rendered at 150 DPI, base64-encoded as PNG, then sent to the vision model
    for a full description. Use this for scanned PDFs, figures, charts, or diagrams.

    Args:
        s3_uri: S3 URI of the PDF.
        page_range: Which pages to process. Use "all", a single page like "3",
                    or a range like "1-5". Capped at MAX_PDF_PAGES (default 30).

    Returns:
        JSON string: {"pages": [{"page": N, "description": "..."}], "total_pages": T}
    """
    try:
        conv = image_cache.current_conversation()
        _, key = _parse_s3_uri(s3_uri)
        ext = os.path.splitext(key)[1].lower()

        # Resolve the file from the cache by s3_uri FIRST — this is the turn-2
        # hot path. If the file was registered on turn 1, we already know its
        # file_id, page count, and have every page PNG cached. We can serve the
        # image encodings with NO S3 download and NO PDF open/render.
        meta = image_cache.find_file_by_s3_uri(conv, s3_uri)
        file_id = meta.get("file_id") if meta else None
        total = int(meta.get("pages") or 0) if meta else 0

        if ext != ".pdf":
            return json.dumps({
                "error": f"Cannot rasterize '{ext}' pages without LibreOffice.",
                "hint": "For .docx/.pptx/.xlsx, the text (including any embedded "
                        "image inventory) was already extracted by "
                        "read_document_from_s3. To inspect an embedded picture, "
                        "export the file to PDF and re-upload.",
            })

        # Lazy-loaded PDF handle + bytes, only materialized on an actual raster miss.
        state = {"doc": None, "total": total, "file_id": file_id}

        def _ensure_doc():
            """Download + open the PDF only when we truly need to rasterize.

            Prefers cached PDF bytes (turn-1 :pdf entry) over an S3 GET.
            """
            if state["doc"] is not None:
                return state["doc"]
            pdf_bytes = None
            if state["file_id"]:
                pdf_bytes = image_cache.get_pdf_bytes(conv, state["file_id"])
            if pdf_bytes is None:
                bucket, k = _parse_s3_uri(s3_uri)
                pdf_bytes = _download_bytes(bucket, k)
                fid = image_cache.sha16(pdf_bytes)
                state["file_id"] = state["file_id"] or fid
                image_cache.set_pdf_bytes(conv, state["file_id"], pdf_bytes)
            d = pdfium.PdfDocument(pdf_bytes)
            state["doc"] = d
            state["total"] = len(d)
            return d

        # If we couldn't resolve total pages from cache, we must open the doc.
        if total <= 0:
            _ensure_doc()
            total = state["total"]
            file_id = state["file_id"]

        # Parse page_range: "all", "3", "1-5", "6,9", or a mix like "2,4-6".
        indices = _parse_pages(page_range, total)

        prompt = (
            "This is page {n} of a PDF document. "
            "Describe ALL content in full detail: text, tables, charts, images, diagrams, "
            "headers, footers, annotations, and any data values visible."
        )

        # Metric: exactly what this vision request will send to the LLM. One image
        # payload per requested page — NOT the whole document.
        logger.info("[imgsel] request file=%s total_pages=%d requested='%s' "
                    "pages_sent=%s n_images=%d",
                    file_id, total, page_range,
                    [i + 1 for i in indices], len(indices))

        results = []
        _bytes_sent = 0
        for i in indices:
            fid = state["file_id"] or file_id

            def _raster(idx=i):
                # Only reached on a raster cache MISS — now we need the doc.
                d = _ensure_doc()
                return _render_page_png(d, idx, _RASTER_DPI)

            # Rasterize once per page (cached), then vision once per page+prompt (cached).
            img_bytes = image_cache.get_or_rasterize(conv, fid, i + 1, _raster)
            _bytes_sent += len(img_bytes)
            page_prompt = prompt.format(n=i + 1)

            def _vision(b=img_bytes, p=page_prompt):
                return _vision_call(base64.b64encode(b).decode("utf-8"), p)

            description = image_cache.get_or_vision(
                conv, fid, f"page:{i + 1}", page_prompt, _vision
            )
            results.append({"page": i + 1, "description": description})

        # Metric: what actually went to the vision model for this request vs. the
        # cost of sending the whole document. Makes the context saving measurable.
        pages_sent = len(indices)
        logger.info("[imgsel] sent file=%s pages_sent=%d/%d image_bytes=%d "
                    "pct_of_doc=%.0f%%",
                    file_id, pages_sent, total, _bytes_sent,
                    (100.0 * pages_sent / total) if total else 0.0)

        if state["doc"] is not None:
            state["doc"].close()
        return json.dumps({
            "pages": results,
            "total_pages": total,
            "pages_sent_to_vision": [i + 1 for i in indices],
            "image_payload_bytes": _bytes_sent,
        })
    except Exception as exc:
        logger.exception("extract_images_from_pdf failed for %s", s3_uri)
        return json.dumps({"error": str(exc)})


@tool
def analyze_image_regions(s3_uri: str, regions: str, question: str) -> str:
    """Crop and analyze specific spatial regions of an image stored in S3.

    Use this for targeted analysis: a signature block, a specific chart, a table,
    a stamp, or any bounded area within a larger document image.

    Args:
        s3_uri: S3 URI of the image (PNG, JPEG, etc.).
        regions: JSON array of crop regions. Each element:
                 {"x": int, "y": int, "w": int, "h": int, "label": "optional name"}
                 Coordinates are in pixels from the top-left corner.
                 Example: '[{"x":0,"y":0,"w":400,"h":200,"label":"header"}]'
        question: What to ask about each cropped region.

    Returns:
        JSON array, one result per region: [{"label": "...", "analysis": "..."}]
    """
    try:
        bucket, key = _parse_s3_uri(s3_uri)
        img_bytes = _download_bytes(bucket, key)
        img = Image.open(io.BytesIO(img_bytes)).convert("RGB")

        region_defs = json.loads(regions)
        conv = image_cache.current_conversation()
        file_id = image_cache.sha16(img_bytes)
        results = []

        for region in region_defs:
            x, y, w, h = region["x"], region["y"], region["w"], region["h"]
            label = region.get("label", f"region_{x}_{y}")
            region_prompt = f"This is a cropped region labelled '{label}'. {question}"
            rh = image_cache.phash(json.dumps(region, sort_keys=True))

            def _vision(rx=x, ry=y, rw=w, rh_=h, p=region_prompt):
                cropped = img.crop((rx, ry, rx + rw, ry + rh_))
                buf = io.BytesIO()
                cropped.save(buf, format="PNG")
                return _vision_call(base64.b64encode(buf.getvalue()).decode("utf-8"), p)

            analysis = image_cache.get_or_vision(
                conv, file_id, f"region:{rh}", region_prompt, _vision
            )
            results.append({"label": label, "analysis": analysis})

        return json.dumps(results)
    except Exception as exc:
        logger.exception("analyze_image_regions failed for %s", s3_uri)
        return json.dumps({"error": str(exc)})


@tool
def request_document_image(s3_uri: str, pages: str = "", regions: str = "",
                           question: str = "") -> str:
    """SENTINEL: visually inspect specific pages or regions of a document.

    Call this ONLY when the answer genuinely requires looking at the image —
    signatures, stamps, seals, handwriting, chart/figure shapes, photographs, page
    layout, or content the extracted text does not contain. For questions the
    document TEXT already answers, do NOT call this tool.

    Results are cached per conversation: the same page/region + question is served
    instantly on repeat, and rasterized pages are reused across questions.

    Args:
        s3_uri:   S3 URI of the document (PDF or image).
        pages:    Pages to inspect for PDFs: "4", "1-3", or "all". Ignored for images.
        regions:  JSON array of bounding boxes [{"x","y","w","h","label"}] to crop
                  (applies to a single image, or rasterize page 1 of a PDF first).
        question: What to determine from the visual content.

    Returns:
        JSON with per-page or per-region analysis (cache-backed).
    """
    q = question or ("Describe all visual content in full detail: text, tables, "
                     "charts, diagrams, signatures, stamps, and annotations.")
    try:
        if regions.strip():
            # Region analysis path (image or rasterized page 1)
            key_lower = s3_uri.lower()
            if key_lower.endswith(".pdf"):
                # Rasterize page 1 to a temp image in S3-less flow is complex; for the
                # POC, region analysis targets standalone images. Guide the model.
                return json.dumps({
                    "note": "Region cropping applies to image files. For a PDF, first "
                            "call request_document_image with pages to rasterize, then "
                            "ask about the region in text.",
                })
            return analyze_image_regions(s3_uri, regions, q)

        # Page path for PDFs; direct vision for standalone images. Office XML
        # formats have no rasterizable pages without LibreOffice — guide the model.
        low = s3_uri.lower()
        if low.endswith(".pdf"):
            return extract_images_from_pdf(s3_uri, pages or "all")
        if low.endswith((".docx", ".pptx", ".xlsx")):
            return json.dumps({
                "note": "This is an Office XML file. Its text (and any embedded "
                        "image inventory) was already extracted. Page rasterization "
                        "requires LibreOffice, which is not installed. Answer from "
                        "the extracted text, or ask the user to export to PDF.",
            })
        return read_image_from_s3(s3_uri, q)
    except Exception as exc:
        logger.exception("request_document_image failed for %s", s3_uri)
        return json.dumps({"error": str(exc)})


# ---------------------------------------------------------------------------
# Turn-1 rasterization prefetch — sentinel-friendly warm-up.
# Rasterizes every PDF page in the background so a follow-up image question
# skips the raster step. Vision is NOT run here — that stays on-demand behind
# `request_document_image`, preserving the "text-first" cost model.
# ---------------------------------------------------------------------------
import threading
from concurrent.futures import ThreadPoolExecutor


def _render_page_png(doc, page_index: int, dpi: int) -> bytes:
    """Render one PDF page to PNG bytes with pypdfium2.

    pdfium's `scale` is a 72-DPI multiplier, so scale = dpi/72 reproduces the
    prior PyMuPDF `Matrix(dpi/72)` rasterization at the same resolution.
    """
    page = doc[page_index]
    pil_image = page.render(scale=dpi / 72).to_pil().convert("RGB")
    buf = io.BytesIO()
    pil_image.save(buf, format="PNG")
    return buf.getvalue()


def _rasterize_one(pdf_bytes: bytes, page_index: int) -> bytes:
    doc = pdfium.PdfDocument(pdf_bytes)
    try:
        return _render_page_png(doc, page_index, _RASTER_DPI)
    finally:
        doc.close()


def prefetch_rasterization(conversation_id: str, file_id: str,
                           pdf_bytes: bytes, total_pages: int) -> None:
    """Rasterize up to MAX_PDF_PAGES pages in a background thread and warm the LRU.

    Returns immediately; does not block the caller. Bounded parallelism keeps
    the microVM responsive for concurrent user turns.
    """
    n = min(total_pages, _MAX_PAGES)
    if n <= 0:
        return

    def _bg():
        logger.info("[cache] PREFETCH start conv=%s file=%s pages=%d",
                    conversation_id, file_id, n)
        try:
            with ThreadPoolExecutor(max_workers=2) as pool:
                for i in range(n):
                    def _raster(idx=i):
                        return _rasterize_one(pdf_bytes, idx)
                    # get_or_rasterize handles the cache check + store atomically.
                    pool.submit(image_cache.get_or_rasterize,
                                conversation_id, file_id, i + 1, _raster)
            logger.info("[cache] PREFETCH done conv=%s file=%s pages=%d",
                        conversation_id, file_id, n)
        except Exception:
            logger.exception("[cache] PREFETCH failed conv=%s file=%s",
                             conversation_id, file_id)

    threading.Thread(target=_bg, daemon=True, name="raster-prefetch").start()
