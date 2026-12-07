"""
Deterministic, library-only content extraction. NO model calls here.

Turn-1 extraction uses these helpers exclusively. Vision (Bedrock) is reserved
for the turn-2+ `request_document_image` sentinel path only.

Supported inputs (by extension):
  .pdf                         -> PyPDF text layer; OCR fallback for scanned pages
  .png .jpg .jpeg .tif .tiff .bmp .gif .webp
                               -> pytesseract OCR
  .docx                        -> python-docx  (text + tables + image inventory)
  .pptx                        -> python-pptx  (per-slide text + notes)
  .xlsx                        -> openpyxl     (per-sheet cell values)

Legacy binary Office formats (.doc .ppt .xls) and ODF/RTF are NOT supported —
they require LibreOffice, which is intentionally not installed to keep the image
small. Ask the user to re-save as .docx/.pptx/.xlsx or export to PDF.

Libraries used (all local, no network, no LLM):
  pypdfium2        page rasterization for OCR
  Pillow (PIL)     image normalization
  pytesseract      OCR engine binding (needs system `tesseract-ocr`)
  python-docx      native .docx text + table extraction
  python-pptx      native .pptx slide text extraction
  openpyxl         native .xlsx cell extraction
  pypdf            text-layer extraction
"""

import io
import logging
import os

logger = logging.getLogger(__name__)

# Rasterization DPI for OCR fallback. Higher = better OCR, slower.
_OCR_DPI = int(os.environ.get("OCR_DPI", "200"))
_OCR_LANG = os.environ.get("OCR_LANG", "eng")
# A PDF page with fewer than this many extracted chars is treated as scanned
# (image-only) and routed to OCR.
_MIN_TEXT_CHARS_PER_PAGE = int(os.environ.get("MIN_TEXT_CHARS_PER_PAGE", "20"))
_MAX_PAGES = int(os.environ.get("MAX_PDF_PAGES", "30"))

_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".gif", ".webp"}
# Legacy binary + ODF/RTF formats we cannot handle without LibreOffice.
_UNSUPPORTED_OFFICE = {".doc", ".ppt", ".xls", ".odt", ".odp", ".ods", ".rtf"}


# ---------------------------------------------------------------------------
# PDF text extraction (PyPDF) with per-page OCR fallback (pytesseract)
# ---------------------------------------------------------------------------
def pdf_to_text(pdf_bytes: bytes) -> tuple[str, int, bool]:
    """Extract text from a PDF using the text layer, OCR'ing scanned pages.

    Returns (text, total_pages, used_ocr).
    """
    import pypdfium2 as pdfium
    from pypdf import PdfReader

    used_ocr = False
    parts: list[str] = []

    try:
        reader = PdfReader(io.BytesIO(pdf_bytes))
        total = len(reader.pages)
    except Exception:
        reader = None
        total = 0

    # Open with pypdfium2 too (for OCR rasterization of scanned pages).
    doc = pdfium.PdfDocument(pdf_bytes)
    total = total or len(doc)
    npages = min(total, _MAX_PAGES)

    for i in range(npages):
        text = ""
        if reader is not None:
            try:
                text = (reader.pages[i].extract_text() or "").strip()
            except Exception:
                text = ""
        if len(text) < _MIN_TEXT_CHARS_PER_PAGE:
            # Scanned / image-only page -> OCR it.
            ocr_text = _ocr_pdf_page(doc, i)
            if ocr_text.strip():
                used_ocr = True
                text = ocr_text.strip()
        parts.append(f"--- Page {i + 1} ---\n{text}")

    doc.close()
    return "\n\n".join(parts).strip(), total, used_ocr


def _ocr_pdf_page(doc, page_index: int) -> str:
    """Rasterize one PDF page and OCR it. Library-only, no model."""
    import pytesseract

    try:
        # pdfium `scale` is a 72-DPI multiplier, matching the prior
        # PyMuPDF Matrix(_OCR_DPI/72) rasterization resolution.
        page = doc[page_index]
        img = page.render(scale=_OCR_DPI / 72).to_pil().convert("RGB")
        return pytesseract.image_to_string(img, lang=_OCR_LANG)
    except Exception:
        logger.exception("OCR failed for page %d", page_index)
        return ""


# ---------------------------------------------------------------------------
# Standalone image OCR
# ---------------------------------------------------------------------------
def image_to_text(img_bytes: bytes) -> str:
    """OCR a standalone image with pytesseract. Library-only, no model."""
    import pytesseract
    from PIL import Image

    img = Image.open(io.BytesIO(img_bytes))
    if img.mode not in ("RGB", "L"):
        img = img.convert("RGB")
    return pytesseract.image_to_string(img, lang=_OCR_LANG).strip()


# ---------------------------------------------------------------------------
# Native .docx extraction (python-docx): text + tables + image inventory
# ---------------------------------------------------------------------------
def docx_to_text(docx_bytes: bytes) -> str:
    """Extract text, tables, and an embedded-image inventory from a .docx."""
    from docx import Document

    doc = Document(io.BytesIO(docx_bytes))
    parts: list[str] = []

    for para in doc.paragraphs:
        if para.text.strip():
            parts.append(para.text.strip())

    for ti, table in enumerate(doc.tables, start=1):
        parts.append(f"\n[Table {ti}]")
        for row in table.rows:
            cells = [c.text.strip().replace("\n", " ") for c in row.cells]
            parts.append(" | ".join(cells))

    # Inventory embedded images (bytes extracted separately by docx_images()).
    img_count = sum(
        1 for rel in doc.part.rels.values()
        if "image" in rel.reltype
    )
    if img_count:
        parts.append(f"\n[Document contains {img_count} embedded image(s). "
                     "Use request_document_image to inspect them visually.]")

    return "\n".join(parts).strip()


def docx_images(docx_bytes: bytes) -> list[bytes]:
    """Return raw bytes of every embedded image in a .docx (for the image path)."""
    from docx import Document

    doc = Document(io.BytesIO(docx_bytes))
    out: list[bytes] = []
    for rel in doc.part.rels.values():
        if "image" in rel.reltype:
            try:
                out.append(rel.target_part.blob)
            except Exception:
                continue
    return out


# ---------------------------------------------------------------------------
# Native .pptx extraction (python-pptx): per-slide text frames + speaker notes
# ---------------------------------------------------------------------------
def pptx_to_text(pptx_bytes: bytes) -> tuple[str, int]:
    """Extract slide text (and notes) from a .pptx. Returns (text, slide_count)."""
    from pptx import Presentation

    prs = Presentation(io.BytesIO(pptx_bytes))
    parts: list[str] = []
    slides = list(prs.slides)
    for si, slide in enumerate(slides, start=1):
        parts.append(f"--- Slide {si} ---")
        for shape in slide.shapes:
            if shape.has_text_frame:
                for para in shape.text_frame.paragraphs:
                    line = "".join(run.text for run in para.runs).strip()
                    if line:
                        parts.append(line)
            if getattr(shape, "has_table", False):
                for row in shape.table.rows:
                    cells = [c.text.strip().replace("\n", " ") for c in row.cells]
                    parts.append(" | ".join(cells))
        # Speaker notes.
        try:
            if slide.has_notes_slide:
                notes = slide.notes_slide.notes_text_frame.text.strip()
                if notes:
                    parts.append(f"[Notes] {notes}")
        except Exception:
            pass
    return "\n".join(parts).strip(), len(slides)


# ---------------------------------------------------------------------------
# Native .xlsx extraction (openpyxl): per-sheet cell values
# ---------------------------------------------------------------------------
def xlsx_to_text(xlsx_bytes: bytes) -> tuple[str, int]:
    """Extract cell values from every sheet of a .xlsx. Returns (text, sheet_count).

    Uses data_only=True so cached formula results are returned rather than the
    formula text. Empty trailing cells are trimmed per row.
    """
    from openpyxl import load_workbook

    wb = load_workbook(io.BytesIO(xlsx_bytes), read_only=True, data_only=True)
    parts: list[str] = []
    sheets = wb.sheetnames
    for name in sheets:
        ws = wb[name]
        parts.append(f"--- Sheet: {name} ---")
        for row in ws.iter_rows(values_only=True):
            vals = ["" if v is None else str(v) for v in row]
            while vals and vals[-1] == "":
                vals.pop()
            if vals:
                parts.append(" | ".join(vals))
    wb.close()
    return "\n".join(parts).strip(), len(sheets)


# ---------------------------------------------------------------------------
# Top-level dispatcher
# ---------------------------------------------------------------------------
def extract_any(file_bytes: bytes, ext: str) -> dict:
    """Extract text from any supported file, using ONLY local libraries.

    Returns:
      {
        "text": str,            # extracted text (may include OCR output)
        "pages": int,           # page count (PDF/office-as-pdf), else 0
        "used_ocr": bool,       # whether OCR was used
        "pdf_bytes": bytes|None,# normalized PDF bytes (for rasterization reuse)
        "kind": "pdf"|"image"|"docx"|"office-pdf",
      }
    """
    ext = ext.lower()

    if ext == ".pdf":
        text, pages, used_ocr = pdf_to_text(file_bytes)
        return {"text": text, "pages": pages, "used_ocr": used_ocr,
                "pdf_bytes": file_bytes, "kind": "pdf"}

    if ext in _IMAGE_EXTS:
        text = image_to_text(file_bytes)
        return {"text": text, "pages": 1, "used_ocr": True,
                "pdf_bytes": None, "kind": "image"}

    if ext == ".docx":
        text = docx_to_text(file_bytes)
        return {"text": text, "pages": 0, "used_ocr": False,
                "pdf_bytes": None, "kind": "docx"}

    if ext == ".pptx":
        text, slides = pptx_to_text(file_bytes)
        return {"text": text, "pages": slides, "used_ocr": False,
                "pdf_bytes": None, "kind": "pptx"}

    if ext == ".xlsx":
        text, sheets = xlsx_to_text(file_bytes)
        return {"text": text, "pages": sheets, "used_ocr": False,
                "pdf_bytes": None, "kind": "xlsx"}

    if ext in _UNSUPPORTED_OFFICE:
        raise ValueError(
            f"'{ext}' is a legacy/ODF format that requires LibreOffice, which is "
            "not installed. Please re-save the file as .docx, .pptx, or .xlsx, or "
            "export it to PDF, then upload again."
        )

    raise ValueError(f"Unsupported extension for library extraction: {ext}")
