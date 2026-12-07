"""
PDF generation tool: produce a richly formatted report from markdown-like content
and upload it to S3. Uses ReportLab for PDF construction.

Rendering features:
  - Headings (#, ##, ###, ####) with a styled hierarchy
  - Inline markdown: **bold**, *italic*/_italic_, `code`
  - Markdown tables (| a | b |) with wrapped cell text and zebra striping
  - Bullet lists (-, *) and numbered lists (1. 2. ...), including nested indent
  - Horizontal rules (--- / ***)
  - Blockquotes (>)
  - Embedded charts via the CHART:<chart_id> directive (rendered by generate_chart)
"""

import base64
import html
import io
import json
import logging
import os
import re
from urllib.parse import urlparse

import boto3
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (
    HRFlowable,
    Image as RLImage,
    ListFlowable,
    ListItem,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)
from strands import tool

from tools.chart_store import get_chart

logger = logging.getLogger(__name__)

_S3 = boto3.client("s3", region_name=os.environ.get("AWS_REGION", "us-east-1"))

# Palette
_C_TITLE   = colors.HexColor("#12233b")
_C_H1      = colors.HexColor("#16213e")
_C_H2      = colors.HexColor("#0f3460")
_C_H3      = colors.HexColor("#1f4e79")
_C_ACCENT  = colors.HexColor("#1f4e79")
_C_RULE    = colors.HexColor("#c8d8e8")
_C_TH_BG   = colors.HexColor("#1f4e79")
_C_ROW_A   = colors.HexColor("#eef4fa")
_C_ROW_B   = colors.white
_C_CODE_BG = colors.HexColor("#eef1f5")


def _parse_s3_uri(s3_uri: str) -> tuple[str, str]:
    p = urlparse(s3_uri)
    return p.netloc, p.path.lstrip("/")


def _inline(text: str) -> str:
    """Convert inline markdown to ReportLab mini-HTML markup.

    Handles **bold**, *italic* / _italic_, `code`, and links [text](url).
    Escapes HTML special characters first so raw content is safe.
    """
    s = html.escape(text, quote=False)

    # Inline code `code` -> monospace with subtle background
    s = re.sub(
        r"`([^`]+)`",
        r'<font face="Courier" backColor="#eef1f5">\1</font>',
        s,
    )
    # Links [label](url) -> underlined blue link
    s = re.sub(
        r"\[([^\]]+)\]\((https?://[^\s)]+)\)",
        r'<link href="\2"><font color="#1f4e79"><u>\1</u></font></link>',
        s,
    )
    # Bold **text** or __text__
    s = re.sub(r"\*\*([^*]+)\*\*", r"<b>\1</b>", s)
    s = re.sub(r"__([^_]+)__", r"<b>\1</b>", s)
    # Italic *text* or _text_ (avoid touching already-consumed bold markers)
    s = re.sub(r"(?<!\*)\*(?!\*)([^*]+)\*(?!\*)", r"<i>\1</i>", s)
    s = re.sub(r"(?<!_)_(?!_)([^_]+)_(?!_)", r"<i>\1</i>", s)
    return s


def _styles() -> dict:
    base = getSampleStyleSheet()
    return {
        "title": ParagraphStyle(
            "DocTitle", parent=base["Title"], fontSize=22, leading=26,
            spaceAfter=6, textColor=_C_TITLE,
        ),
        "h1": ParagraphStyle(
            "H1", parent=base["Heading1"], fontSize=15, leading=19,
            spaceBefore=16, spaceAfter=6, textColor=_C_H1,
        ),
        "h2": ParagraphStyle(
            "H2", parent=base["Heading2"], fontSize=12.5, leading=16,
            spaceBefore=12, spaceAfter=4, textColor=_C_H2,
        ),
        "h3": ParagraphStyle(
            "H3", parent=base["Heading3"], fontSize=11, leading=14,
            spaceBefore=10, spaceAfter=3, textColor=_C_H3,
        ),
        "body": ParagraphStyle(
            "Body", parent=base["Normal"], fontSize=10, leading=15,
            spaceAfter=6, alignment=TA_LEFT,
        ),
        "bullet": ParagraphStyle(
            "Bullet", parent=base["Normal"], fontSize=10, leading=15, spaceAfter=2,
        ),
        "quote": ParagraphStyle(
            "Quote", parent=base["Normal"], fontSize=10, leading=15,
            leftIndent=14, textColor=colors.HexColor("#444444"),
            borderColor=_C_RULE, borderWidth=0, spaceAfter=6, italic=True,
        ),
        "th": ParagraphStyle(
            "TH", parent=base["Normal"], fontSize=9.5, leading=12,
            textColor=colors.white, fontName="Helvetica-Bold",
        ),
        "td": ParagraphStyle(
            "TD", parent=base["Normal"], fontSize=9.5, leading=12.5,
        ),
    }


def _is_table_row(line: str) -> bool:
    return line.startswith("|") and line.count("|") >= 2


def _is_separator_row(line: str) -> bool:
    # e.g. |---|:--:|---| — cells contain only -, :, spaces
    if not _is_table_row(line):
        return False
    cells = [c.strip() for c in line.strip().strip("|").split("|")]
    return all(set(c) <= set("-: ") and "-" in c for c in cells if c) and any(cells)


def _split_row(line: str) -> list[str]:
    return [c.strip() for c in line.strip().strip("|").split("|")]


def _build_table(rows: list[list[str]], styles: dict, page_width: float) -> Table:
    """Build a styled table with wrapped cell paragraphs.

    First row is treated as the header. Column widths are distributed evenly.
    """
    header, *body = rows
    ncols = max(len(r) for r in rows)

    def _norm(r):
        return r + [""] * (ncols - len(r))

    header = _norm(header)
    body = [_norm(r) for r in body]

    col_w = page_width / ncols
    data = [[Paragraph(_inline(c), styles["th"]) for c in header]]
    for r in body:
        data.append([Paragraph(_inline(c), styles["td"]) for c in r])

    tbl = Table(data, colWidths=[col_w] * ncols, repeatRows=1)
    tbl.setStyle(TableStyle([
        ("BACKGROUND",    (0, 0), (-1, 0), _C_TH_BG),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [_C_ROW_A, _C_ROW_B]),
        ("GRID",          (0, 0), (-1, -1), 0.4, _C_RULE),
        ("LINEBELOW",     (0, 0), (-1, 0), 0.8, _C_TH_BG),
        ("VALIGN",        (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING",   (0, 0), (-1, -1), 6),
        ("RIGHTPADDING",  (0, 0), (-1, -1), 6),
        ("TOPPADDING",    (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
    ]))
    return tbl


def _flush_list(items: list[tuple[str, bool]], styles: dict, story: list) -> None:
    """Render accumulated list items. items = [(text, ordered), ...]."""
    if not items:
        return
    ordered = items[0][1]
    li = [ListItem(Paragraph(_inline(t), styles["bullet"]), leftIndent=12)
          for t, _ in items]
    story.append(ListFlowable(
        li,
        bulletType="1" if ordered else "bullet",
        bulletColor=_C_ACCENT,
        bulletFontSize=9,
        leftIndent=16,
        spaceBefore=2,
        spaceAfter=6,
    ))
    items.clear()


_ORDERED_RE = re.compile(r"^\d+[.)]\s+(.*)")
_BULLET_RE = re.compile(r"^[-*+]\s+(.*)")


def _build_pdf(title: str, content: str) -> bytes:
    """Build a richly formatted PDF from markdown-like content and return bytes."""
    buf = io.BytesIO()
    doc = SimpleDocTemplate(
        buf, pagesize=A4,
        rightMargin=2 * cm, leftMargin=2 * cm,
        topMargin=2.2 * cm, bottomMargin=2 * cm,
        title=title,
    )
    styles = _styles()
    page_width = A4[0] - 4 * cm

    story: list = [
        Paragraph(_inline(title), styles["title"]),
        HRFlowable(width="100%", thickness=1.5, color=_C_ACCENT, spaceAfter=10),
    ]

    table_rows: list[list[str]] = []
    list_items: list[tuple[str, bool]] = []

    def flush_table():
        if table_rows:
            story.append(Spacer(1, 0.15 * cm))
            story.append(_build_table(table_rows, styles, page_width))
            story.append(Spacer(1, 0.3 * cm))
            table_rows.clear()

    def flush_list():
        _flush_list(list_items, styles, story)

    for raw in content.splitlines():
        line = raw.rstrip()
        stripped = line.strip()

        # Embedded chart: CHART:<chart_id> (or legacy raw base64)
        if stripped.startswith("CHART:"):
            flush_list(); flush_table()
            ref = stripped[6:].strip()
            try:
                img_bytes = get_chart(ref)
                if img_bytes is None:
                    img_bytes = base64.b64decode(ref)
                rl_img = RLImage(io.BytesIO(img_bytes),
                                 width=page_width, height=page_width * 0.56)
                story.append(Spacer(1, 0.2 * cm))
                story.append(rl_img)
                story.append(Spacer(1, 0.4 * cm))
            except Exception as exc:
                logger.warning("Failed to embed chart image: %s", exc)
            continue

        # Table rows
        if _is_table_row(stripped):
            flush_list()
            if _is_separator_row(stripped):
                continue
            table_rows.append(_split_row(stripped))
            continue
        flush_table()

        # Blank line
        if not stripped:
            flush_list()
            story.append(Spacer(1, 0.15 * cm))
            continue

        # Horizontal rule
        if re.fullmatch(r"(-{3,}|\*{3,}|_{3,})", stripped):
            flush_list()
            story.append(HRFlowable(width="100%", thickness=0.6,
                                    color=_C_RULE, spaceBefore=4, spaceAfter=6))
            continue

        # Headings
        if stripped.startswith("#"):
            flush_list()
            level = len(stripped) - len(stripped.lstrip("#"))
            text = stripped[level:].strip()
            key = {1: "h1", 2: "h2", 3: "h3"}.get(level, "h3")
            story.append(Paragraph(_inline(text), styles[key]))
            continue

        # Blockquote
        if stripped.startswith(">"):
            flush_list()
            story.append(Paragraph(_inline(stripped.lstrip(">").strip()), styles["quote"]))
            continue

        # Ordered list
        m = _ORDERED_RE.match(stripped)
        if m:
            list_items.append((m.group(1), True))
            continue
        # Unordered list
        m = _BULLET_RE.match(stripped)
        if m:
            list_items.append((m.group(1), False))
            continue

        # Body paragraph
        flush_list()
        story.append(Paragraph(_inline(stripped), styles["body"]))

    flush_list()
    flush_table()

    doc.build(story)
    return buf.getvalue()


@tool
def generate_pdf_report(
    content: str,
    output_s3_uri: str,
    title: str = "Document Analysis Report",
) -> str:
    """Generate a richly formatted PDF report and upload it to S3.

    The content supports Markdown-style formatting:
    - Headings:      lines starting with #, ##, ### (rendered as a styled hierarchy)
    - Inline styles: **bold**, *italic*, `code`, and [links](https://...)
    - Tables:        pipe rows like `| Field | Value |` with a `|---|---|` separator;
                     cell text wraps automatically and rows are zebra-striped
    - Lists:         `- item` / `* item` for bullets, `1. item` for numbered lists
    - Blockquotes:   lines starting with `>`
    - Rules:         a line of `---` becomes a horizontal divider
    - Charts:        a line `CHART:<chart_id>` embeds a chart produced by generate_chart

    Workflow for reports with charts:
    1. Call generate_chart() with a JSON spec to get {"chart_id": "..."}
    2. Insert a line "CHART:<chart_id>" into the content string at the desired spot
    3. Call generate_pdf_report() — the chart is embedded at that position

    Do NOT add a provenance/"Source" section or restate the input S3 URI in the report
    body; the report should read as a standalone professional document.

    Args:
        content: The report body (Markdown-style text as described above).
        output_s3_uri: Destination S3 URI (e.g. s3://my-bucket/reports/analysis.pdf).
        title: Title displayed at the top of the report.

    Returns:
        JSON string: {"s3_uri": "...", "size_bytes": N} on success,
                     or {"error": "..."} on failure.
    """
    try:
        pdf_bytes = _build_pdf(title, content)
        bucket, key = _parse_s3_uri(output_s3_uri)
        _S3.put_object(Bucket=bucket, Key=key, Body=pdf_bytes,
                       ContentType="application/pdf")
        logger.info("PDF report written to %s (%d bytes)", output_s3_uri, len(pdf_bytes))
        return json.dumps({"s3_uri": output_s3_uri, "size_bytes": len(pdf_bytes)})
    except Exception as exc:
        logger.exception("generate_pdf_report failed")
        return json.dumps({"error": str(exc)})
