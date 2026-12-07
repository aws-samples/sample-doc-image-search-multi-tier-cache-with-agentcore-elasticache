"""
Streamlit UI for the Document Processing Agent on Amazon Bedrock AgentCore.

AWS-branded interface with:
  - Header banner featuring the AWS logo and a highlighted application name
  - Rich section styling using the AWS color palette (Squid Ink / Smile Orange)
  - Staged progress bar during agent invocation
  - Document uploads, presigned artifact URLs, and multi-session sidebar

Run locally:
    streamlit run streamlit_app.py

Config auto-loads from CloudFormation stack outputs (default stack "doc-agent").
Override with env vars DOC_AGENT_STACK and AWS_REGION.
"""

import base64
import json
import os
import re
import time

import boto3
import streamlit as st

import agent_backend as be

# Backend: the deployed multi-tier-cache document agent on AgentCore.
BACKEND_DOC = "Doc Agent (deployed)"
BACKENDS = [BACKEND_DOC]

# Curated dropdown of Bedrock inference profiles. First entry is the default.
MODEL_OPTIONS = [
    ("Claude Sonnet 5 (default)",       "us.anthropic.claude-sonnet-5"),
    ("Claude Opus 5",                    "us.anthropic.claude-opus-5"),
    ("Claude Opus 4.8",                  "us.anthropic.claude-opus-4-8"),
    ("Claude Opus 4.7",                  "us.anthropic.claude-opus-4-7"),
    ("Claude Sonnet 4.6",                "us.anthropic.claude-sonnet-4-6"),
    ("Claude Haiku 4.5 (fastest)",       "us.anthropic.claude-haiku-4-5-20251001-v1:0"),
    ("Claude Sonnet 4.5",                "us.anthropic.claude-sonnet-4-5-20250929-v1:0"),
]
MODEL_LABELS = [m[0] for m in MODEL_OPTIONS]
MODEL_BY_LABEL = {m[0]: m[1] for m in MODEL_OPTIONS}
DEFAULT_MODEL_LABEL = MODEL_LABELS[0]

# ----------------------------------------------------------------------------
# Page config + AWS brand palette
# ----------------------------------------------------------------------------
st.set_page_config(
    page_title="AWS Intelligent Document Processing Agent",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded",
)

AWS_SQUID_INK = "#232F3E"
AWS_ORANGE = "#FF9900"
AWS_ORANGE_DK = "#EC7211"
AWS_BLUE = "#00A1C9"
AWS_SLATE = "#37475A"
AWS_LIGHT = "#F2F3F3"

ASSETS_DIR = os.path.join(os.path.dirname(__file__), "assets")


def _aws_logo_data_uri() -> str:
    path = os.path.join(ASSETS_DIR, "aws_logo.svg")
    with open(path, "rb") as f:
        b64 = base64.b64encode(f.read()).decode()
    return f"data:image/svg+xml;base64,{b64}"


def _inject_css():
    st.markdown(
        f"""
        <style>
        .stApp {{ background: {AWS_LIGHT}; }}

        /* Header banner */
        .aws-header {{
            display: flex; align-items: center; gap: 18px;
            background: linear-gradient(90deg, {AWS_SQUID_INK} 0%, {AWS_SLATE} 100%);
            padding: 18px 26px; border-radius: 12px; margin-bottom: 6px;
            box-shadow: 0 4px 14px rgba(35,47,62,0.25);
            border-bottom: 4px solid {AWS_ORANGE};
        }}
        .aws-header img {{ height: 46px; }}
        .aws-title-wrap {{ display: flex; flex-direction: column; }}
        .aws-app-name {{
            font-size: 26px; font-weight: 800; letter-spacing: 0.3px; margin: 0;
            color: #FFFFFF; line-height: 1.15;
        }}
        .aws-app-name .hl {{
            background: {AWS_ORANGE}; color: {AWS_SQUID_INK};
            padding: 1px 10px; border-radius: 6px; margin-left: 2px;
        }}
        .aws-subtitle {{ color: #D5DBDB; font-size: 13.5px; margin-top: 4px; }}
        .aws-badges {{ margin-top: 8px; }}
        .aws-badge {{
            display: inline-block; font-size: 11px; font-weight: 600;
            color: #FFFFFF; background: rgba(255,153,0,0.18);
            border: 1px solid {AWS_ORANGE}; border-radius: 20px;
            padding: 2px 10px; margin-right: 6px;
        }}

        /* Section heading chips */
        .aws-section {{
            display: flex; align-items: center; gap: 8px;
            color: {AWS_SQUID_INK}; font-weight: 700; font-size: 15px;
            border-left: 4px solid {AWS_ORANGE}; padding: 4px 0 4px 10px;
            margin: 6px 0 10px 0;
        }}

        /* Sidebar */
        section[data-testid="stSidebar"] {{ background: {AWS_SQUID_INK}; }}
        section[data-testid="stSidebar"] * {{ color: #FFFFFF; }}
        section[data-testid="stSidebar"] .stButton button {{
            background: {AWS_SLATE}; color: #FFFFFF; border: 1px solid #4A5A6E;
            border-radius: 8px; text-align: left; font-size: 13px;
        }}
        section[data-testid="stSidebar"] .stButton button:hover {{
            border-color: {AWS_ORANGE}; background: #45566B;
        }}

        /* Primary buttons */
        .stButton button[kind="primary"] {{
            background: {AWS_ORANGE}; color: {AWS_SQUID_INK}; font-weight: 700;
            border: none;
        }}

        /* Chat message cards */
        div[data-testid="stChatMessage"] {{
            background: #FFFFFF; border: 1px solid #E1E4E8; border-radius: 12px;
            padding: 6px 14px; box-shadow: 0 1px 3px rgba(0,0,0,0.05);
        }}

        /* Artifact download pill */
        .aws-artifact a {{
            display: inline-block; background: {AWS_SQUID_INK}; color: #FFFFFF !important;
            text-decoration: none; padding: 8px 14px; border-radius: 8px;
            font-weight: 600; font-size: 13px; margin-top: 6px;
            border: 1px solid {AWS_ORANGE};
        }}
        .aws-artifact a:hover {{ background: {AWS_ORANGE_DK}; }}
        .aws-artifact .ttl {{ color: #687078; font-size: 11px; margin-left: 8px; }}

        .conv-id {{ color: {AWS_SLATE}; font-size: 12px; }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def _header():
    st.markdown(
        f"""
        <div class="aws-header">
            <img src="{_aws_logo_data_uri()}" alt="AWS"/>
            <div class="aws-title-wrap">
                <div class="aws-app-name">Intelligent Document Processing <span class="hl">Agent</span></div>
                <div class="aws-subtitle">Powered by Amazon Bedrock AgentCore · Strands Agents SDK · Claude Sonnet 5</div>
                <div class="aws-badges">
                    <span class="aws-badge">Multi-modal</span>
                    <span class="aws-badge">AgentCore Memory</span>
                    <span class="aws-badge">PDF Reports</span>
                    <span class="aws-badge">Vision + OCR</span>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ----------------------------------------------------------------------------
# Init
# ----------------------------------------------------------------------------
@st.cache_resource
def _init():
    return be.s3_client(), be.agent_client(), be.logs_client(), be.load_config()


_inject_css()
s3, agent, logs, cfg = _init()
BUCKET = cfg["bucket"]

# Make the deployed Artifact MCP ARN available so the agent can
# use HTML/PDF/DOCX/PPTX generation tools.
if cfg.get("mcp_runtime_id") and not os.environ.get("ARTIFACT_MCP_ARN"):
    try:
        _acct = boto3.client("sts").get_caller_identity()["Account"]  # noqa
    except Exception:
        _acct = None
    # Reuse the ARN CloudFormation already stored via SSM/outputs
    try:
        _cfn = boto3.client("cloudformation", region_name=cfg["region"])
        _outs = {o["OutputKey"]: o["OutputValue"]
                 for o in _cfn.describe_stacks(StackName="artifact-mcp")["Stacks"][0]["Outputs"]}
        if _outs.get("McpRuntimeArn"):
            os.environ["ARTIFACT_MCP_ARN"] = _outs["McpRuntimeArn"]
    except Exception:
        pass




if "session" not in st.session_state:
    st.session_state.session = be.new_session()

_header()


def _section(icon, label):
    st.markdown(f'<div class="aws-section">{icon}&nbsp;{label}</div>', unsafe_allow_html=True)


def _render_artifacts(artifacts):
    for art in artifacts:
        try:
            url = be.presign(s3, BUCKET, art["key"])
            st.markdown(
                f'<div class="aws-artifact"><a href="{url}" target="_blank">📥 '
                f'{art["label"]}</a><span class="ttl">presigned · valid ~1 hour</span></div>',
                unsafe_allow_html=True,
            )
        except Exception:
            st.caption(f"(artifact {art['label']} unavailable)")


# ----------------------------------------------------------------------------
# Sidebar — session management
# ----------------------------------------------------------------------------
with st.sidebar:
    st.markdown(
        f'<div style="display:flex;align-items:center;gap:10px;margin-bottom:6px;">'
        f'<img src="{_aws_logo_data_uri()}" style="height:30px;"/>'
        f'<span style="font-weight:800;font-size:16px;">Doc Agent</span></div>',
        unsafe_allow_html=True,
    )
    st.caption(f"Runtime · {cfg['runtime_id']}")
    st.caption(f"Region · {cfg['region']}")

    if st.button("➕  New chat", use_container_width=True, type="primary"):
        st.session_state.session = be.new_session()
        st.rerun()

    st.divider()
    st.markdown("**💬 Conversations**")

    active_id = st.session_state.session["conversation_id"]
    sessions = be.list_sessions(s3, BUCKET)
    for sess in sessions:
        cid = sess["conversation_id"]
        title = sess.get("title", "Untitled")[:38]
        ts = sess.get("updated_at", "")[:16].replace("T", " ")
        c1, c2 = st.columns([0.82, 0.18])
        with c1:
            if st.button(f"{'🟢 ' if cid == active_id else '💠 '}{title}\n{ts}",
                         key=f"open_{cid}", use_container_width=True):
                loaded = be.load_session(s3, BUCKET, cid)
                if loaded:
                    st.session_state.session = loaded
                    st.rerun()
        with c2:
            if st.button("🗑", key=f"del_{cid}", use_container_width=True):
                be.delete_session(s3, BUCKET, cid)
                if cid == active_id:
                    st.session_state.session = be.new_session()
                st.rerun()

    if not sessions:
        st.caption("No saved conversations yet.")

    st.divider()
    with st.expander("🪵 Runtime logs"):
        if st.button("Refresh logs", use_container_width=True):
            st.rerun()
        tab1, tab2 = st.tabs(["Doc Agent", "Artifact MCP"])
        now_ms = int(time.time() * 1000)
        with tab1:
            try:
                evs = be.fetch_run_events(logs, cfg["runtime_id"], now_ms - 600_000, now_ms, limit=120)
                lines = [(e.get("message") or "").strip() for e in evs
                         if "GET /ping" not in (e.get("message") or "")]
                st.code("\n".join(lines[-60:]) if lines else "No recent activity.", language="log")
            except Exception as exc:
                st.caption(f"Log fetch unavailable: {exc}")
        with tab2:
            mcp_id = cfg.get("mcp_runtime_id", "")
            if not mcp_id:
                st.caption("Artifact MCP runtime not detected.")
            else:
                try:
                    evs = be.fetch_run_events(logs, mcp_id, now_ms - 600_000, now_ms, limit=120)
                    lines = [(e.get("message") or "").strip() for e in evs
                             if "GET /ping" not in (e.get("message") or "")
                             and "PingRequest" not in (e.get("message") or "")]
                    st.code("\n".join(lines[-60:]) if lines else "No recent MCP activity.", language="log")
                except Exception as exc:
                    st.caption(f"MCP log fetch unavailable: {exc}")
    st.caption(f"Doc Agent:\n`/aws/bedrock-agentcore/runtimes/{cfg['runtime_id']}-DEFAULT`")
    if cfg.get("mcp_runtime_id"):
        st.caption(f"Artifact MCP:\n`/aws/bedrock-agentcore/runtimes/{cfg['mcp_runtime_id']}-DEFAULT`")


# ----------------------------------------------------------------------------
# Main — chat
# ----------------------------------------------------------------------------
session = st.session_state.session
_section("🗂️", session.get("title", "New chat"))

# Resolve current model for the session (fallback to default for old sessions)
_current_model = session.get("model_id") or ""
_current_label = next(
    (label for label, mid in MODEL_OPTIONS if mid == _current_model),
    DEFAULT_MODEL_LABEL,
)

top_l, top_m, top_r = st.columns([0.32, 0.34, 0.34])
with top_l:
    st.markdown(
        f'<span class="conv-id">Conversation ID · <code>{session["conversation_id"]}</code></span>',
        unsafe_allow_html=True,
    )
with top_m:
    _current_backend = session.get("backend") or BACKEND_DOC
    picked_backend = st.selectbox(
        "🎯 Backend",
        BACKENDS,
        index=BACKENDS.index(_current_backend) if _current_backend in BACKENDS else 0,
        key=f"backend_{session['conversation_id']}",
        help="Doc Agent runs on the deployed AgentCore runtime.",
    )
    session["backend"] = picked_backend
with top_r:
    picked = st.selectbox(
        "🧠 Model for this chat",
        MODEL_LABELS,
        index=MODEL_LABELS.index(_current_label),
        key=f"model_{session['conversation_id']}",
        help="Applied to the next message. Different chats can use different models.",
    )
    session["model_id"] = MODEL_BY_LABEL[picked]

_UNESCAPED_DOLLAR = re.compile(r"(?<!\\)\$")


def _escape_dollars(text: str) -> str:
    """Escape every unescaped `$` so Streamlit / KaTeX does not treat it as a
    math delimiter. Model responses commonly contain currency like `$10.38M`,
    which KaTeX would otherwise render as math and produce garbled output
    (Unicode math symbols, eaten `$` signs, doubled text).

    Streamlit renders `\\$` as a literal `$`.
    """
    if not text:
        return text
    return _UNESCAPED_DOLLAR.sub(r"\\$", text)


def _safe_markdown(text: str, **kwargs) -> None:
    """Drop-in replacement for st.markdown that neutralizes LaTeX in model text."""
    st.markdown(_escape_dollars(text), **kwargs)


def _render_step(s):
    """Render one structured step with origin badge and timing."""
    if isinstance(s, str):
        # Backward compat with old sessions that stored plain strings
        st.markdown(f"• {s}")
        return
    origin = s.get("origin", "local")
    icon = "🌐" if origin == "mcp" else ("⚙️" if origin == "local" else "•")
    badge_color = "#EC7211" if origin == "mcp" else "#37475A"
    badge_text = "MCP" if origin == "mcp" else "LOCAL"
    dur = s.get("duration_ms")
    dur_txt = f"{dur/1000:.1f}s" if dur else "—"
    detail = f" · {_escape_dollars(s['detail'])}" if s.get("detail") else ""
    err = (f"  \n<span style='color:#c0392b;font-size:12px'>⚠ "
           f"{_escape_dollars(s['error'])}</span>") if s.get("error") else ""
    st.markdown(
        f'{icon} <span style="background:{badge_color};color:#fff;font-size:10px;'
        f'padding:1px 6px;border-radius:10px;font-weight:600;">{badge_text}</span>'
        f' <code>{s.get("name","?")}</code>'
        f' <span style="color:#687078;font-size:12px">({dur_txt})</span>'
        f'{detail}{err}',
        unsafe_allow_html=True,
    )


def _render_cache_badge(cache: dict) -> None:
    if not cache:
        return
    h, m = cache.get("hits", 0), cache.get("misses", 0)
    if not (h or m):
        return
    total = h + m
    ratio = f"{100 * h / total:.0f}%" if total else "—"
    by = cache.get("by_kind", {})
    detail = []
    for kind in ("summary", "text", "raster", "vision"):
        s = by.get(kind)
        if s:
            detail.append(f"{kind}: {s['hit']}/{s['hit'] + s['miss']}")
    color = "#2e7d32" if h >= m else "#EC7211"
    detail_txt = " · ".join(detail)
    st.markdown(
        f'<div style="margin-top:6px;font-size:12px;">'
        f'<span style="background:{color};color:#fff;padding:2px 8px;'
        f'border-radius:10px;font-weight:600;">💾 CACHE</span> '
        f'<span style="color:#37475A;">{h} hit / {m} miss ({ratio})'
        f'{" · " + detail_txt if detail_txt else ""}</span></div>',
        unsafe_allow_html=True,
    )


for msg in session["messages"]:
    avatar = "🧑‍💼" if msg["role"] == "user" else "🤖"
    with st.chat_message(msg["role"], avatar=avatar):
        _safe_markdown(msg["content"])
        steps = msg.get("steps", [])
        if steps:
            mcp_count = sum(1 for s in steps if isinstance(s, dict) and s.get("origin") == "mcp")
            label = f"🔍 Agent activity — {len(steps)} steps"
            if mcp_count:
                label += f" ({mcp_count} via MCP)"
            with st.expander(label):
                for s in steps:
                    _render_step(s)
        _render_cache_badge(msg.get("cache") or {})
        _render_artifacts(msg.get("artifacts", []))

_section("📎", "Attach a document (optional)")
# Keyed on conversation_id so switching sessions clears the uploader state — files
# stay associated with the chat they were attached in and are not shared across chats.
uploaded = st.file_uploader(
    "Upload PDF, image, or video",
    type=["pdf", "png", "jpg", "jpeg", "tiff", "bmp", "gif", "webp",
          "mp4", "m4v", "mov", "mp3", "wav", "m4a", "flac"],
    label_visibility="collapsed",
    key=f"upload_{session['conversation_id']}",
)

prompt = st.chat_input("Ask the agent to read, analyze, or generate a report...")

if prompt:
    cid = session["conversation_id"]

    s3_uri, upload_note = None, ""
    if uploaded is not None:
        s3_uri = be.upload_file(s3, BUCKET, cid, uploaded.name, uploaded.getvalue(), uploaded.type)
        upload_note = f"\n\n📎 Attached: `{uploaded.name}`"

    guidance = (
        f"\n\n[If you generate any PDF report, save it under "
        f"{be.artifact_dir_uri(BUCKET, cid)} with a descriptive filename, and confirm the S3 URI.]"
    )

    with st.chat_message("user", avatar="🧑‍💼"):
        _safe_markdown(prompt + upload_note)
    user_msg = {"role": "user", "content": prompt + upload_note}
    if s3_uri:
        user_msg["attachment"] = {"name": uploaded.name, "s3_uri": s3_uri}
    session["messages"].append(user_msg)
    if session.get("title", "New chat") == "New chat":
        session["title"] = prompt[:48]

    start_ts = time.time()
    start_ms = int(start_ts * 1000)
    with st.chat_message("assistant", avatar="🤖"):
        # Staged progress bar
        progress = st.progress(0, text="Preparing request...")
        if s3_uri:
            progress.progress(12, text="Uploaded document to Amazon S3...")
        status = st.status("Agent is working...", expanded=True)
        placeholder = st.empty()
        acc = ""
        steps: list = []
        try:
            model_id = session.get("model_id") or None
            # ---------------- Deployed AgentCore route ----------------
            progress.progress(30, text=f"Invoking AgentCore Runtime ({picked})...")
            status.write(f"📤 Request sent to AgentCore Runtime using **{picked}** — agent is reasoning and calling tools.")
            got_first = False
            for piece in be.invoke_agent_stream(agent, cfg, cid, prompt + guidance,
                                                s3_uri=s3_uri, model_id=model_id):
                if not got_first:
                    progress.progress(60, text="Receiving response...")
                    got_first = True
                acc += piece
                pct = min(90, 60 + len(acc) // 80)
                progress.progress(pct, text="Generating response...")
                placeholder.markdown(_escape_dollars(acc) + "▌")
            placeholder.markdown(_escape_dollars(acc) if acc else "_(no content)_")
        except Exception as exc:
            acc = f"**Invocation failed:** {exc}"
            placeholder.markdown(_escape_dollars(acc))

        # Pull the real agent steps from CloudWatch for the deployed runtime.
        progress.progress(94, text="Fetching agent activity log...")
        cache_activity: dict = {"hits": 0, "misses": 0, "by_kind": {}, "detail": []}
        time.sleep(3)
        end_ms = int(time.time() * 1000)
        try:
            events = be.fetch_run_events(logs, cfg["runtime_id"], start_ms, end_ms)
            mcp_events = be.fetch_mcp_events(logs, cfg.get("mcp_runtime_id", ""),
                                             start_ms, end_ms)
            steps = be.extract_steps(events, mcp_events)
            cache_activity = be.extract_cache_activity(events)
        except Exception:
            steps = []
        if steps:
            mcp_ct = sum(1 for s in steps if s.get("origin") == "mcp")
            label = f"Agent activity — {len(steps)} steps"
            if mcp_ct:
                label += f" ({mcp_ct} via MCP)"
            status.update(label=label, state="complete")
            for s in steps:
                dur = s.get("duration_ms")
                dur_txt = f"{dur/1000:.1f}s" if dur else "—"
                origin_tag = "MCP" if s.get("origin") == "mcp" else "LOCAL"
                status.write(f"• `{s.get('name')}`  [{origin_tag}, {dur_txt}]")
        else:
            status.update(label="Agent activity", state="complete")
            status.write("No tool calls recorded (direct response).")

        # Live cache summary — makes the sentinel/LRU visible per turn
        if cache_activity.get("hits") or cache_activity.get("misses"):
            h = cache_activity["hits"]; m = cache_activity["misses"]
            by = cache_activity.get("by_kind", {})
            parts = [f"**Doc cache** · {h} HIT / {m} MISS"]
            for kind in ("summary", "text", "raster", "vision"):
                stats = by.get(kind)
                if stats:
                    parts.append(f"{kind}: {stats['hit']} hit / {stats['miss']} miss")
            status.write("  · ".join(parts))

        progress.progress(96, text="Checking for generated artifacts...")
        artifacts = be.list_new_artifacts(s3, BUCKET, cid, start_ts)
        _render_artifacts(artifacts)
        progress.progress(100, text=f"Done in {time.time()-start_ts:.0f}s")
        time.sleep(0.4)
        progress.empty()

    session["messages"].append(
        {"role": "assistant", "content": acc, "artifacts": artifacts,
         "steps": steps, "cache": cache_activity})
    be.save_session(s3, BUCKET, session)
    st.session_state.session = session
    st.rerun()
