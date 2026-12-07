"""
Shared in-process chart store.

Charts rendered by `generate_chart` are large PNGs. Passing their base64 through
the model context inflates token usage and can exceed the output token limit.
Instead, rendered PNG bytes are cached here under a short id, and only that id is
returned to the model. `generate_pdf_report` resolves the id back to bytes when it
embeds the chart.

The agent runs as a single-worker container, so a module-level dict is shared
across all tool calls within the process.
"""

import base64
import threading

_LOCK = threading.Lock()
_STORE: dict[str, bytes] = {}


def put_chart(chart_id: str, png_bytes: bytes) -> None:
    with _LOCK:
        _STORE[chart_id] = png_bytes


def get_chart(chart_id: str) -> bytes | None:
    with _LOCK:
        return _STORE.get(chart_id)


def get_chart_b64(chart_id: str) -> str | None:
    data = get_chart(chart_id)
    return base64.b64encode(data).decode("utf-8") if data is not None else None
