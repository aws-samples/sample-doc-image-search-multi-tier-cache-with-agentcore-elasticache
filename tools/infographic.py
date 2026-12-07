"""
Infographic tool — generate charts and plots as PNG images embedded in reports.

Renders bar, line, pie, donut, horizontal-bar, and scatter charts using
Matplotlib. Returns base64-encoded PNG bytes that can be embedded directly
into a ReportLab PDF via generate_pdf_report's CHART directive.

The agent supplies chart specs as JSON; this tool renders them without any
external network calls.
"""

import base64
import io
import json
import logging
import uuid

import matplotlib
matplotlib.use("Agg")  # non-interactive backend — no display required
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
from strands import tool

from tools.chart_store import put_chart

logger = logging.getLogger(__name__)

# Corporate colour palette
_PALETTE = [
    "#1f4e79", "#2e75b6", "#5ba3d0", "#92c5de",
    "#f0a500", "#e05c2e", "#6aab3e", "#9b59b6",
    "#e74c3c", "#1abc9c",
]

_FIG_DPI = 150


def _palette(n: int) -> list[str]:
    """Return n colours, cycling the palette if needed."""
    return [_PALETTE[i % len(_PALETTE)] for i in range(n)]


def _fig_to_png(fig) -> bytes:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=_FIG_DPI, bbox_inches="tight",
                facecolor="white", edgecolor="none")
    plt.close(fig)
    buf.seek(0)
    return buf.read()


def _fig_to_b64(fig) -> str:
    return base64.b64encode(_fig_to_png(fig)).decode("utf-8")


def _render_bar(spec: dict) -> str:
    labels   = spec["labels"]
    values   = spec["values"]
    title    = spec.get("title", "")
    xlabel   = spec.get("xlabel", "")
    ylabel   = spec.get("ylabel", "")
    colors_  = spec.get("colors", _palette(len(labels)))

    fig, ax = plt.subplots(figsize=(8, 4.5))
    bars = ax.bar(labels, values, color=colors_, edgecolor="white", linewidth=0.8)
    ax.bar_label(bars, fmt="%.1f", padding=3, fontsize=9)
    ax.set_title(title, fontsize=13, fontweight="bold", pad=10)
    ax.set_xlabel(xlabel, fontsize=10)
    ax.set_ylabel(ylabel, fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)
    ax.yaxis.grid(True, linestyle="--", alpha=0.5)
    ax.set_axisbelow(True)
    plt.xticks(rotation=30, ha="right", fontsize=9)
    plt.tight_layout()
    return _fig_to_b64(fig)


def _render_horizontal_bar(spec: dict) -> str:
    labels   = spec["labels"]
    values   = spec["values"]
    title    = spec.get("title", "")
    xlabel   = spec.get("xlabel", "")
    colors_  = spec.get("colors", _palette(len(labels)))

    fig, ax = plt.subplots(figsize=(8, max(3, len(labels) * 0.55)))
    bars = ax.barh(labels, values, color=colors_, edgecolor="white")
    ax.bar_label(bars, fmt="%.1f", padding=3, fontsize=9)
    ax.set_title(title, fontsize=13, fontweight="bold", pad=10)
    ax.set_xlabel(xlabel, fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)
    ax.xaxis.grid(True, linestyle="--", alpha=0.5)
    ax.set_axisbelow(True)
    ax.invert_yaxis()
    plt.tight_layout()
    return _fig_to_b64(fig)


def _render_line(spec: dict) -> str:
    series  = spec["series"]   # [{"label": "...", "values": [...]}]
    labels  = spec["labels"]   # x-axis tick labels
    title   = spec.get("title", "")
    xlabel  = spec.get("xlabel", "")
    ylabel  = spec.get("ylabel", "")
    markers = spec.get("markers", True)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    for i, s in enumerate(series):
        ax.plot(
            labels, s["values"],
            label=s["label"],
            color=_PALETTE[i % len(_PALETTE)],
            marker="o" if markers else None,
            linewidth=2,
            markersize=5,
        )
    ax.set_title(title, fontsize=13, fontweight="bold", pad=10)
    ax.set_xlabel(xlabel, fontsize=10)
    ax.set_ylabel(ylabel, fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)
    ax.yaxis.grid(True, linestyle="--", alpha=0.5)
    ax.set_axisbelow(True)
    if len(series) > 1:
        ax.legend(fontsize=9)
    plt.xticks(rotation=30, ha="right", fontsize=9)
    plt.tight_layout()
    return _fig_to_b64(fig)


def _render_pie(spec: dict, donut: bool = False) -> str:
    labels  = spec["labels"]
    values  = spec["values"]
    title   = spec.get("title", "")
    colors_ = spec.get("colors", _palette(len(labels)))

    fig, ax = plt.subplots(figsize=(6, 5))
    wedge_props = {"linewidth": 1, "edgecolor": "white"}
    wedges, texts, autotexts = ax.pie(
        values,
        labels=None,
        colors=colors_,
        autopct="%1.1f%%",
        startangle=140,
        wedgeprops=wedge_props,
        pctdistance=0.75 if donut else 0.6,
    )
    for at in autotexts:
        at.set_fontsize(9)
        at.set_color("white" if not donut else "black")

    if donut:
        centre = plt.Circle((0, 0), 0.55, color="white")
        ax.add_patch(centre)

    ax.legend(
        wedges, labels,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.12),
        ncol=min(3, len(labels)),
        fontsize=9,
        frameon=False,
    )
    ax.set_title(title, fontsize=13, fontweight="bold", pad=10)
    plt.tight_layout()
    return _fig_to_b64(fig)


def _render_scatter(spec: dict) -> str:
    series  = spec["series"]   # [{"label": "...", "x": [...], "y": [...]}]
    title   = spec.get("title", "")
    xlabel  = spec.get("xlabel", "")
    ylabel  = spec.get("ylabel", "")

    fig, ax = plt.subplots(figsize=(7, 4.5))
    for i, s in enumerate(series):
        ax.scatter(s["x"], s["y"], label=s["label"],
                   color=_PALETTE[i % len(_PALETTE)], alpha=0.75, s=60)
    ax.set_title(title, fontsize=13, fontweight="bold", pad=10)
    ax.set_xlabel(xlabel, fontsize=10)
    ax.set_ylabel(ylabel, fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(True, linestyle="--", alpha=0.4)
    if len(series) > 1:
        ax.legend(fontsize=9)
    plt.tight_layout()
    return _fig_to_b64(fig)


def _render_stacked_bar(spec: dict) -> str:
    categories = spec["labels"]           # x-axis groups
    series     = spec["series"]           # [{"label": "...", "values": [...]}]
    title      = spec.get("title", "")
    xlabel     = spec.get("xlabel", "")
    ylabel     = spec.get("ylabel", "")

    x      = np.arange(len(categories))
    bottom = np.zeros(len(categories))
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for i, s in enumerate(series):
        vals = np.array(s["values"], dtype=float)
        ax.bar(x, vals, bottom=bottom, label=s["label"],
               color=_PALETTE[i % len(_PALETTE)], edgecolor="white", linewidth=0.8)
        bottom += vals

    ax.set_xticks(x)
    ax.set_xticklabels(categories, rotation=30, ha="right", fontsize=9)
    ax.set_title(title, fontsize=13, fontweight="bold", pad=10)
    ax.set_xlabel(xlabel, fontsize=10)
    ax.set_ylabel(ylabel, fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)
    ax.yaxis.grid(True, linestyle="--", alpha=0.5)
    ax.set_axisbelow(True)
    ax.legend(fontsize=9, loc="upper right")
    plt.tight_layout()
    return _fig_to_b64(fig)


_RENDERERS = {
    "bar":            _render_bar,
    "horizontal_bar": _render_horizontal_bar,
    "line":           _render_line,
    "pie":            lambda s: _render_pie(s, donut=False),
    "donut":          lambda s: _render_pie(s, donut=True),
    "scatter":        _render_scatter,
    "stacked_bar":    _render_stacked_bar,
}


@tool
def generate_chart(chart_spec: str) -> str:
    """Render a chart or infographic from a JSON specification and return a short chart id.

    The rendered PNG is cached server-side; only a compact `chart_id` is returned to
    keep the model context small. Embed the chart inside a `generate_pdf_report`
    content block using the directive:  CHART:<chart_id>

    Supported chart types and their required JSON fields:

    **bar** — vertical bar chart
    ```json
    {
      "type": "bar",
      "title": "Revenue by Quarter",
      "labels": ["Q1", "Q2", "Q3", "Q4"],
      "values": [120, 145, 132, 168],
      "xlabel": "Quarter",
      "ylabel": "Revenue ($K)",
      "colors": ["#1f4e79", "#2e75b6", "#5ba3d0", "#92c5de"]
    }
    ```

    **horizontal_bar** — horizontal bar chart (good for ranked lists)
    ```json
    {
      "type": "horizontal_bar",
      "title": "Top Risk Factors",
      "labels": ["Payment Default", "Scope Creep", "IP Dispute"],
      "values": [85, 60, 40],
      "xlabel": "Risk Score"
    }
    ```

    **line** — single or multi-series line chart
    ```json
    {
      "type": "line",
      "title": "Monthly Spend",
      "labels": ["Jan", "Feb", "Mar", "Apr"],
      "xlabel": "Month",
      "ylabel": "USD",
      "series": [
        {"label": "Actual",   "values": [10000, 12000, 11500, 13000]},
        {"label": "Budget",   "values": [11000, 11000, 12000, 12000]}
      ]
    }
    ```

    **pie** — pie chart
    ```json
    {
      "type": "pie",
      "title": "Cost Breakdown",
      "labels": ["Compute", "Storage", "Support"],
      "values": [55, 30, 15]
    }
    ```

    **donut** — donut chart (same schema as pie)

    **stacked_bar** — stacked bar chart
    ```json
    {
      "type": "stacked_bar",
      "title": "Headcount by Department",
      "labels": ["2022", "2023", "2024"],
      "xlabel": "Year",
      "ylabel": "Headcount",
      "series": [
        {"label": "Engineering", "values": [30, 35, 42]},
        {"label": "Sales",       "values": [20, 22, 25]},
        {"label": "Support",     "values": [10, 12, 14]}
      ]
    }
    ```

    **scatter** — scatter plot
    ```json
    {
      "type": "scatter",
      "title": "Cost vs Complexity",
      "xlabel": "Complexity Score",
      "ylabel": "Cost ($K)",
      "series": [
        {"label": "Projects", "x": [1, 2, 3, 4, 5], "y": [10, 25, 18, 40, 35]}
      ]
    }
    ```

    Args:
        chart_spec: JSON string following one of the schemas above.

    Returns:
        JSON string: {"chart_id": "<id>", "type": "<chart_type>"} on success,
        or {"error": "..."} on failure. Use the chart_id in a CHART:<chart_id>
        line inside generate_pdf_report content to embed the chart.
    """
    try:
        spec  = json.loads(chart_spec)
        ctype = spec.get("type", "bar").lower()
        if ctype not in _RENDERERS:
            return json.dumps({
                "error": f"Unknown chart type '{ctype}'. "
                         f"Supported: {', '.join(_RENDERERS)}"
            })
        # Renderers return base64; decode once to cache raw PNG bytes server-side.
        b64 = _RENDERERS[ctype](spec)
        chart_id = f"chart_{uuid.uuid4().hex[:12]}"
        put_chart(chart_id, base64.b64decode(b64))
        logger.info("Chart rendered: type=%s id=%s", ctype, chart_id)
        return json.dumps({"chart_id": chart_id, "type": ctype})
    except json.JSONDecodeError as exc:
        return json.dumps({"error": f"Invalid JSON in chart_spec: {exc}"})
    except Exception as exc:
        logger.exception("generate_chart failed")
        return json.dumps({"error": str(exc)})
