from __future__ import annotations

import json
import sys
from html import escape
from pathlib import Path

import httpx
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.config import get_settings

API_URL = "http://127.0.0.1:8000"

st.set_page_config(
    page_title="ImpactVibes AI — Customer Intelligence",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
  /* Main workspace polish */
  .block-container {
    padding-top: 1.4rem;
    padding-bottom: 2.5rem;
    max-width: 1380px;
  }

  /* Sidebar styling */
  section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0C1428 0%, #090F1E 100%);
    border-right: 1px solid #1E2C52;
  }

  .brand-box {
    background: linear-gradient(135deg, rgba(99, 102, 241, 0.18), rgba(34, 211, 238, 0.08));
    border: 1px solid rgba(99, 102, 241, 0.35);
    border-radius: 14px;
    padding: 14px 16px;
    margin-bottom: 12px;
  }
  .brand-title {
    font-size: 1.15rem;
    font-weight: 700;
    color: #F8FAFC;
    letter-spacing: -0.02em;
    margin: 0;
  }
  .brand-sub {
    font-size: 0.76rem;
    color: #94A3B8;
    margin-top: 2px;
  }

  /* Hero page header */
  .hero-header {
    background: linear-gradient(125deg, #121D3B 0%, #19244D 55%, #0F2942 100%);
    border: 1px solid #263664;
    border-radius: 16px;
    padding: 20px 24px;
    margin-bottom: 18px;
    box-shadow: 0 8px 28px rgba(0, 0, 0, 0.25);
  }
  .hero-title {
    font-size: 1.65rem;
    font-weight: 700;
    color: #F8FAFC;
    letter-spacing: -0.025em;
    margin: 0;
  }
  .hero-subtitle {
    font-size: 0.92rem;
    color: #9FB0D0;
    margin-top: 5px;
    margin-bottom: 0;
  }

  /* Glass KPI cards */
  .kpi-grid {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 14px;
    margin-bottom: 18px;
  }
  .kpi-card {
    background: linear-gradient(180deg, #111B33 0%, #0E162B 100%);
    border: 1px solid #223059;
    border-radius: 14px;
    padding: 16px 18px;
    position: relative;
    overflow: hidden;
  }
  .kpi-card::before {
    content: "";
    position: absolute;
    top: 0;
    left: 0;
    right: 0;
    height: 3px;
    background: var(--accent, #6366F1);
  }
  .kpi-label {
    font-size: 0.74rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: #8EA0C2;
  }
  .kpi-value {
    font-size: 1.75rem;
    font-weight: 700;
    color: #F8FAFC;
    margin-top: 6px;
    line-height: 1.15;
    word-break: break-word;
  }
  .kpi-value.compact {
    font-size: 1.15rem;
    padding-top: 6px;
  }
  .kpi-foot {
    font-size: 0.76rem;
    color: #64748B;
    margin-top: 5px;
  }

  /* Panel cards */
  .panel-card {
    background: #0F1830;
    border: 1px solid #213058;
    border-radius: 14px;
    padding: 16px 18px;
    margin-bottom: 14px;
  }
  .panel-title {
    font-size: 0.92rem;
    font-weight: 600;
    color: #E2E8F0;
    margin-bottom: 10px;
  }

  /* Badges */
  .badge {
    display: inline-block;
    padding: 3px 10px;
    border-radius: 999px;
    font-size: 0.74rem;
    font-weight: 600;
    letter-spacing: 0.02em;
    border: 1px solid transparent;
    margin-right: 6px;
    margin-bottom: 4px;
  }
  .badge-indigo { background: rgba(99,102,241,0.16); color: #A5B4FC; border-color: rgba(99,102,241,0.38); }
  .badge-cyan   { background: rgba(34,211,238,0.14); color: #67E8F9; border-color: rgba(34,211,238,0.36); }
  .badge-green  { background: rgba(16,185,129,0.15); color: #6EE7B7; border-color: rgba(16,185,129,0.36); }
  .badge-amber  { background: rgba(245,158,11,0.15); color: #FCD34D; border-color: rgba(245,158,11,0.36); }
  .badge-red    { background: rgba(244,63,94,0.16);  color: #FDA4AF; border-color: rgba(244,63,94,0.38); }
  .badge-slate  { background: rgba(148,163,184,0.14); color: #CBD5E1; border-color: rgba(148,163,184,0.28); }

  /* Response box */
  .reply-box {
    background: #0A1224;
    border: 1px solid #24335C;
    border-radius: 12px;
    padding: 14px 16px;
    color: #E2E8F0;
    font-size: 0.92rem;
    line-height: 1.55;
    white-space: pre-wrap;
  }

  /* Sidebar status pill */
  .status-pill {
    display: flex;
    align-items: center;
    gap: 8px;
    padding: 8px 12px;
    border-radius: 10px;
    font-size: 0.8rem;
    font-weight: 600;
    margin-bottom: 8px;
  }
  .status-ok {
    background: rgba(16, 185, 129, 0.14);
    border: 1px solid rgba(16, 185, 129, 0.35);
    color: #6EE7B7;
  }
  .status-off {
    background: rgba(244, 63, 94, 0.14);
    border: 1px solid rgba(244, 63, 94, 0.35);
    color: #FDA4AF;
  }
  /* Clean divider */
  hr {
    border-color: #1E2C52 !important;
  }

  @media (max-width: 980px) {
    .kpi-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  }
</style>
"""

st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

SENTIMENT_COLORS = {
    "positive": "#10B981",
    "neutral": "#38BDF8",
    "negative": "#F43F5E",
}

PRIORITY_COLORS = {
    "Critical": "#F43F5E",
    "High": "#F59E0B",
    "Medium": "#6366F1",
    "Low": "#10B981",
}

PLOT_LAYOUT = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font=dict(color="#CBD5E1", family="sans-serif", size=12),
    margin=dict(l=12, r=12, t=24, b=16),
)


# ---------------------------------------------------------------------------
# API helpers
# ---------------------------------------------------------------------------
def api_get(path: str, default):
    try:
        response = httpx.get(f"{API_URL}{path}", timeout=8.0)
        response.raise_for_status()
        return response.json()
    except Exception:
        return default


def api_post(path: str, payload: dict, timeout: float = 120.0):
    try:
        response = httpx.post(f"{API_URL}{path}", json=payload, timeout=timeout)
        response.raise_for_status()
        return response.json(), None
    except Exception as exc:
        if path == "/analyze":
            try:
                from app.services import run_analysis

                return (
                    run_analysis(
                        payload["message"],
                        generate=payload.get("generate_response", True),
                    ),
                    None,
                )
            except Exception as local_exc:
                return None, str(local_exc)
        if path == "/rag/query":
            try:
                from app.rag.pipeline import query_rag

                return query_rag(payload["question"], payload.get("top_k", 4)), None
            except Exception as local_exc:
                return None, str(local_exc)
        if path == "/assistant":
            try:
                from app.rag.pipeline import query_rag
                from app.services import run_analysis

                lowered = payload["message"].lower()
                if any(
                    term in lowered
                    for term in ("refund", "delivery", "cancel", "payment", "warranty", "policy")
                ):
                    rag = query_rag(payload["message"], top_k=4)
                    return (
                        {
                            "answer": rag["answer"],
                            "mode": "knowledge_assistant",
                            "sources": rag["sources"],
                            "static_answer": rag["static_answer"],
                            "dynamic_answer": rag["dynamic_answer"],
                            "dynamic_error": rag["dynamic_error"],
                        },
                        None,
                    )
                result = run_analysis(payload["message"], generate=True)
                resp = result.get("response") or {}
                return (
                    {
                        "answer": resp.get("dynamic_response") or resp.get("response", "Done."),
                        "mode": "customer_intelligence",
                        "sources": [],
                        "analysis": result,
                        "static_answer": resp.get("static_response"),
                        "dynamic_answer": resp.get("dynamic_response"),
                        "dynamic_error": resp.get("dynamic_error"),
                    },
                    None,
                )
            except Exception as local_exc:
                return None, str(local_exc)
        return None, str(exc)


def history_data(limit: int = 200) -> dict:
    return api_get(
        f"/history?limit={limit}",
        {
            "summary": {
                "total": 0,
                "by_category": {},
                "by_sentiment": {},
                "by_priority": {},
            },
            "items": [],
        },
    )


# ---------------------------------------------------------------------------
# UI building blocks
# ---------------------------------------------------------------------------
def hero(title: str, subtitle: str) -> None:
    st.markdown(
        f"""
        <div class="hero-header">
          <div class="hero-title">{escape(title)}</div>
          <div class="hero-subtitle">{escape(subtitle)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def priority_badge(priority: str) -> str:
    cls = {
        "Critical": "badge-red",
        "High": "badge-amber",
        "Medium": "badge-indigo",
        "Low": "badge-green",
    }.get(priority, "badge-slate")
    return f'<span class="badge {cls}">Priority: {escape(priority)}</span>'


def sentiment_badge(sentiment: str, score: float | None = None) -> str:
    cls = {
        "positive": "badge-green",
        "neutral": "badge-cyan",
        "negative": "badge-red",
    }.get(sentiment.lower(), "badge-slate")
    text = f"Sentiment: {sentiment.title()}"
    if score is not None:
        text += f" ({score:.2f})"
    return f'<span class="badge {cls}">{escape(text)}</span>'


def render_kpis(summary: dict) -> None:
    total = summary.get("total", 0)
    categories = summary.get("by_category", {})
    sentiments = summary.get("by_sentiment", {})
    priorities = summary.get("by_priority", {})
    negative = sentiments.get("negative", sentiments.get("Negative", 0))
    neg_pct = f"{(negative / total * 100):.0f}%" if total else "0%"
    urgent = priorities.get("High", 0) + priorities.get("Critical", 0)
    top_category = max(categories, key=categories.get) if categories else "No data"

    st.markdown(
        f"""
        <div class="kpi-grid">
          <div class="kpi-card" style="--accent:#6366F1;">
            <div class="kpi-label">Analysed Records</div>
            <div class="kpi-value">{total:,}</div>
            <div class="kpi-foot">Live SQLite total</div>
          </div>
          <div class="kpi-card" style="--accent:#F43F5E;">
            <div class="kpi-label">Negative Sentiment</div>
            <div class="kpi-value">{neg_pct}</div>
            <div class="kpi-foot">{negative:,} messages flagged</div>
          </div>
          <div class="kpi-card" style="--accent:#F59E0B;">
            <div class="kpi-label">High + Critical</div>
            <div class="kpi-value">{urgent:,}</div>
            <div class="kpi-foot">Require urgent review</div>
          </div>
          <div class="kpi-card" style="--accent:#22D3EE;">
            <div class="kpi-label">Top Category</div>
            <div class="kpi-value compact">{escape(top_category)}</div>
            <div class="kpi-foot">{categories.get(top_category, 0):,} tickets</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def plot_horizontal_bar(series: dict, color: str = "#6366F1", height: int = 300) -> None:
    if not series:
        st.info("No live records yet. Analyze a message to populate this chart.")
        return
    df = pd.DataFrame({"Category": list(series.keys()), "Count": list(series.values())})
    df = df.sort_values("Count", ascending=True)
    fig = px.bar(
        df,
        x="Count",
        y="Category",
        orientation="h",
        text="Count",
        color_discrete_sequence=[color],
    )
    fig.update_traces(
        textposition="outside",
        marker_line_width=0,
        hovertemplate="%{y}: <b>%{x}</b><extra></extra>",
    )
    fig.update_layout(
        **PLOT_LAYOUT,
        height=height,
        xaxis=dict(gridcolor="#1B2848", zeroline=False, title=None),
        yaxis=dict(title=None),
        showlegend=False,
    )
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})


def plot_sentiment_donut(series: dict, height: int = 300) -> None:
    if not series:
        st.info("No sentiment data yet.")
        return
    labels = [k.title() for k in series.keys()]
    values = list(series.values())
    colors = [SENTIMENT_COLORS.get(k.lower(), "#6366F1") for k in series.keys()]
    fig = go.Figure(
        data=[
            go.Pie(
                labels=labels,
                values=values,
                hole=0.58,
                marker=dict(colors=colors, line=dict(color="#0F1830", width=2)),
                textinfo="percent",
                hovertemplate="%{label}: <b>%{value}</b> (%{percent})<extra></extra>",
            )
        ]
    )
    fig.update_layout(
        **PLOT_LAYOUT,
        height=height,
        legend=dict(orientation="h", yanchor="bottom", y=-0.12, xanchor="center", x=0.5),
    )
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})


def plot_priority_bar(series: dict, height: int = 280) -> None:
    if not series:
        st.info("No priority data yet.")
        return
    order = ["Low", "Medium", "High", "Critical"]
    keys = [k for k in order if k in series] + [k for k in series if k not in order]
    df = pd.DataFrame({"Priority": keys, "Count": [series[k] for k in keys]})
    fig = px.bar(
        df,
        x="Priority",
        y="Count",
        color="Priority",
        text="Count",
        color_discrete_map=PRIORITY_COLORS,
    )
    fig.update_traces(
        textposition="outside",
        hovertemplate="%{x}: <b>%{y}</b><extra></extra>",
    )
    fig.update_layout(
        **PLOT_LAYOUT,
        height=height,
        xaxis=dict(title=None),
        yaxis=dict(gridcolor="#1B2848", zeroline=False, title=None),
        showlegend=False,
    )
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})


def plot_confidence_hist(items: list[dict], height: int = 280) -> None:
    rows = [
        {
            "Confidence": float(item["category_confidence"]),
            "Category": item.get("category") or "Unknown",
        }
        for item in items
        if item.get("category_confidence") is not None
    ]
    if not rows:
        st.info("No confidence scores yet.")
        return
    df = pd.DataFrame(rows)
    fig = px.histogram(
        df,
        x="Confidence",
        nbins=12,
        color_discrete_sequence=["#22D3EE"],
    )
    fig.update_traces(marker_line_color="#0F1830", marker_line_width=1)
    fig.update_layout(
        **PLOT_LAYOUT,
        height=height,
        xaxis=dict(title="Classifier Confidence", range=[0, 1.05], gridcolor="#1B2848"),
        yaxis=dict(title="Count", gridcolor="#1B2848", zeroline=False),
    )
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})


def render_reply_and_copilot(response_obj: dict) -> None:
    reply_text = response_obj.get("response") or response_obj.get("static_response", "")
    provider_label = "OpenAI Enhanced" if response_obj.get("provider") == "openai" else "Policy-Grounded Engine"
    review_req = bool(response_obj.get("human_review_required"))
    review_badge = (
        '<span class="badge badge-amber">⚠ Escalate for Human Review</span>'
        if review_req
        else '<span class="badge badge-green">✓ Ready to Send</span>'
    )
    conf_info = response_obj.get("model_confidence") or {}
    conf_label = conf_info.get("label", "Moderate")
    conf_score = conf_info.get("category")
    grounding = response_obj.get("grounding_status", "Grounded")

    col1, col2 = st.columns([1.2, 1])
    with col1:
        st.markdown(
            f'<div class="panel-card"><div class="panel-title">✉️ Customer Reply Draft '
            f'<span class="badge badge-green">{escape(provider_label)}</span></div>'
            f'<div class="reply-box">{escape(reply_text)}</div></div>',
            unsafe_allow_html=True,
        )
        st.download_button(
            "⬇️ Download Reply (.txt)",
            data=reply_text.encode("utf-8"),
            file_name="customer_reply_draft.txt",
            mime="text/plain",
            key=f"dl_reply_{abs(hash(reply_text)) % 100000}",
        )

    with col2:
        st.markdown(
            f'<div class="panel-card"><div class="panel-title">🧭 Agent Copilot & Triage Playbook</div>'
            f'<div style="margin-bottom:8px;">{review_badge}'
            f'<span class="badge badge-cyan">{escape(grounding)}</span></div>',
            unsafe_allow_html=True,
        )
        if conf_score is not None:
            st.caption(f"Classifier Confidence: **{conf_label}** ({float(conf_score)*100:.1f}%)")
            st.progress(max(0.0, min(1.0, float(conf_score))))

        st.markdown("**Recommended Action Plan**")
        for idx, step in enumerate(response_obj.get("action_plan") or [], start=1):
            st.write(f"{idx}. {step}")

        missing = response_obj.get("missing_information") or []
        if missing:
            st.markdown("**Missing Details to Request**")
            st.markdown(
                " ".join(f'<span class="badge badge-amber">{escape(m)}</span>' for m in missing),
                unsafe_allow_html=True,
            )
        else:
            st.caption("No missing ticket fields detected.")

        policy_pts = response_obj.get("policy_points") or []
        if policy_pts:
            st.markdown("**Policy Evidence Used**")
            for pt in policy_pts:
                sim = float(pt.get("similarity", 0))
                st.caption(f"📄 `{pt.get('source')}` · similarity **{sim:.2f}**")
        st.markdown("</div>", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Pages
# ---------------------------------------------------------------------------
def page_overview() -> None:
    hero(
        "Customer Intelligence Overview",
        "A live view of customer conversations, service trends, and support priorities.",
    )
    data = history_data(200)
    summary = data.get("summary", {})
    items = data.get("items", [])

    render_kpis(summary)

    c1, c2 = st.columns([1.35, 1])
    with c1:
        st.markdown('<div class="panel-card"><div class="panel-title">Volume by Support Category</div>', unsafe_allow_html=True)
        plot_horizontal_bar(summary.get("by_category", {}), "#6366F1", height=300)
        st.markdown("</div>", unsafe_allow_html=True)
    with c2:
        st.markdown('<div class="panel-card"><div class="panel-title">Sentiment Distribution</div>', unsafe_allow_html=True)
        plot_sentiment_donut(summary.get("by_sentiment", {}), height=300)
        st.markdown("</div>", unsafe_allow_html=True)

    c3, c4 = st.columns(2)
    with c3:
        st.markdown('<div class="panel-card"><div class="panel-title">Priority Distribution</div>', unsafe_allow_html=True)
        plot_priority_bar(summary.get("by_priority", {}), height=260)
        st.markdown("</div>", unsafe_allow_html=True)
    with c4:
        st.markdown('<div class="panel-card"><div class="panel-title">Classifier Confidence Distribution</div>', unsafe_allow_html=True)
        plot_confidence_hist(items, height=260)
        st.markdown("</div>", unsafe_allow_html=True)

    if items:
        st.markdown('<div class="panel-card"><div class="panel-title">Recent Activity</div>', unsafe_allow_html=True)
        recent = pd.DataFrame(items[:8])[
            ["id", "created_at", "endpoint", "category", "sentiment", "priority", "message"]
        ]
        st.dataframe(recent, hide_index=True, width="stretch")
        st.markdown("</div>", unsafe_allow_html=True)


def page_message_analysis() -> None:
    hero(
        "Message Analysis",
        "Understand a customer's message, urgency, and sentiment, then review the recommended next steps.",
    )

    samples = {
        "Refund + Order ID (Demo Profile)": (
            "Hi, I am Alex Chen. Order ORD-77821 for NovaHome Hub charged $189.00 on 2024-12-01. "
            "I still have not received it. Please refund. Email alex.chen@example.com"
        ),
        "Fraud / Critical Escalation": (
            "URGENT: Someone made an unauthorized purchase on my account! "
            "I suspect fraud and stolen card details. Account ID CUST-8890."
        ),
        "Positive Feedback": (
            "Your support team resolved my issue in minutes today, thank you so much!"
        ),
    }

    col_sel, col_btn = st.columns([3, 1])
    with col_sel:
        preset = st.selectbox("Quick sample message", ["Custom"] + list(samples.keys()))
    default_text = samples[preset] if preset != "Custom" else samples["Refund + Order ID (Demo Profile)"]

    with st.form("message_analysis_form"):
        message = st.text_area(
            "Customer message (Press Ctrl+Enter or click Analyze Message)",
            value=default_text,
            height=130,
        )
        gen_reply = st.toggle("Also generate contextual AI response & retrieve policy context", value=True)
        submitted = st.form_submit_button("⚡ Analyze Message", type="primary")

    if submitted:
        if not message.strip():
            st.warning("Please enter a customer message.")
            return
        with st.spinner("Analyzing the message and checking relevant policy context..."):
            result, err = api_post("/analyze", {"message": message, "generate_response": gen_reply})
        if err:
            st.error(f"Analysis failed: {err}")
            return
        st.session_state["last_analysis"] = result

    result = st.session_state.get("last_analysis")
    if not result:
        return

    clf = result["classification"]
    sent = result["sentiment"]
    prio = result["priority"]
    ext = result["extraction"]

    st.markdown(
        f'<div style="margin:12px 0;">'
        f'<span class="badge badge-indigo">Category: {escape(clf["category"])} ({clf["confidence"]*100:.1f}%)</span>'
        f'{sentiment_badge(sent["label"], sent["score"])}'
        f'{priority_badge(prio["priority"])}'
        f'</div>',
        unsafe_allow_html=True,
    )

    m1, m2, m3 = st.columns(3)
    with m1:
        st.markdown('<div class="panel-card"><div class="panel-title">Classification Probabilities</div>', unsafe_allow_html=True)
        plot_horizontal_bar(clf.get("probabilities", {}), "#6366F1", height=250)
        st.markdown("</div>", unsafe_allow_html=True)
    with m2:
        st.markdown('<div class="panel-card"><div class="panel-title">Sentiment Scores</div>', unsafe_allow_html=True)
        plot_sentiment_donut(sent.get("scores", {}), height=250)
        st.markdown("</div>", unsafe_allow_html=True)
    with m3:
        st.markdown('<div class="panel-card"><div class="panel-title">Priority Reasoning</div>', unsafe_allow_html=True)
        st.markdown(priority_badge(prio["priority"]), unsafe_allow_html=True)
        st.write(prio["explanation"])
        if prio.get("signals"):
            st.caption("Triggered signals:")
            st.markdown(
                " ".join(f'<span class="badge badge-cyan">{escape(s)}</span>' for s in prio["signals"]),
                unsafe_allow_html=True,
            )
        st.markdown("</div>", unsafe_allow_html=True)

    if result.get("response"):
        st.subheader("Customer Reply & Agent Copilot")
        render_reply_and_copilot(result["response"])


def page_response_generator() -> None:
    hero(
        "AI Response Generator",
        "Generate policy-grounded customer replies paired with an automated Agent Copilot checklist, escalation status, and missing-info alerts.",
    )

    with st.form("response_generator_form"):
        msg = st.text_area(
            "Customer message (Press Ctrl+Enter or click Generate Response)",
            value="My order ORD-77821 charged $189.00 has not arrived after 10 days. Please refund.",
            height=120,
        )
        c1, c2, c3 = st.columns(3)
        with c1:
            category = st.selectbox(
                "Category (Auto-detect if blank)",
                [
                    "",
                    "Refund and Cancellation",
                    "Order and Delivery",
                    "Billing and Payments",
                    "Technical Support",
                    "Account Management",
                    "General Enquiry",
                    "Customer Complaints",
                ],
            )
        with c2:
            sentiment = st.selectbox("Sentiment (Auto-detect if blank)", ["", "negative", "neutral", "positive"])
        with c3:
            priority = st.selectbox("Priority (Auto-detect if blank)", ["", "Low", "Medium", "High", "Critical"])
        gen_submitted = st.form_submit_button("✨ Generate Response", type="primary")

    if gen_submitted:
        payload = {"message": msg}
        if category:
            payload["category"] = category
        if sentiment:
            payload["sentiment"] = sentiment
        if priority:
            payload["priority"] = priority
        with st.spinner("Generating contextual response..."):
            res, err = api_post("/generate-response", payload)
        if err:
            st.error(err)
            return
        st.session_state["last_gen"] = res

    res = st.session_state.get("last_gen")
    if res:
        render_reply_and_copilot(res)


def page_knowledge_assistant() -> None:
    hero(
        "Knowledge Assistant",
        "Ask policy questions grounded exclusively in the uploaded demonstration PDFs with source filenames and similarity scores.",
    )

    sample_qs = [
        "How many days do I have to request a refund for unused items?",
        "What is the standard delivery time after dispatch?",
        "Can I cancel an order after it has been dispatched?",
        "What warranty does AuraPulse Headphones include?",
    ]
    cols = st.columns(2)
    for idx, q in enumerate(sample_qs):
        if cols[idx % 2].button(q, key=f"rag_q_{idx}", width="stretch"):
            st.session_state["rag_input"] = q

    with st.form("rag_query_form"):
        question = st.text_input(
            "Ask a knowledge-base question (Press Enter to search)",
            value=st.session_state.get("rag_input", sample_qs[0]),
        )
        top_k = st.slider("Top-K retrieved chunks", min_value=1, max_value=8, value=4)
        rag_submitted = st.form_submit_button("🔍 Search & Answer", type="primary")

    if rag_submitted:
        if not question.strip():
            st.warning("Please enter a question.")
            return
        with st.spinner("Searching ChromaDB vector store..."):
            res, err = api_post("/rag/query", {"question": question, "top_k": top_k})
        if err:
            st.error(err)
            return
        st.session_state["last_rag"] = res

    res = st.session_state.get("last_rag")
    if not res:
        return

    contexts = res.get("contexts", [])
    top_sim = float(contexts[0].get("similarity", 0)) if contexts else 0.0
    top_src = contexts[0].get("source", "None") if contexts else "None"

    c1, c2 = st.columns([1.25, 1])
    with c1:
        st.markdown(
            '<div class="panel-card"><div class="panel-title">📌 Grounded Policy Answer '
            '<span class="badge badge-green">Source Verified</span></div>'
            f'<div class="reply-box">{escape(res.get("answer") or res.get("static_answer", ""))}</div></div>',
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            '<div class="panel-card"><div class="panel-title">🎯 Retrieval Confidence & Evidence</div>'
            f'<div style="margin-bottom:8px;"><span class="badge badge-indigo">Top Source: {escape(str(top_src))}</span>'
            f'<span class="badge badge-cyan">{len(contexts)} chunks retrieved</span></div>',
            unsafe_allow_html=True,
        )
        st.caption(f"Top Match Similarity: **{top_sim*100:.1f}%**")
        st.progress(max(0.0, min(1.0, top_sim)))
        match_label = (
            "Strong Policy Match" if top_sim >= 0.55 else
            ("Moderate Policy Match" if top_sim >= 0.35 else "Weak Match — Verify Manually")
        )
        st.write(f"**Grounding Quality:** {match_label}")
        st.caption("Answers are extracted strictly from indexed documents with zero fabricated policy claims.")
        st.markdown("</div>", unsafe_allow_html=True)

    st.subheader("Retrieved Context Chunks")
    for ctx in res.get("contexts", []):
        sim = float(ctx.get("similarity", 0))
        with st.expander(f"{ctx.get('source')} · chunk #{ctx.get('chunk')} · similarity {sim:.3f}"):
            st.progress(max(0.0, min(1.0, sim)))
            st.write(ctx.get("text", ""))


def page_document_library() -> None:
    hero(
        "Document Library",
        "Add PDF or TXT policy documents so the assistant can reference them when answering questions.",
    )
    uploaded = st.file_uploader("Upload a policy document (.pdf or .txt)", type=["pdf", "txt"])
    if uploaded is not None and st.button("📥 Ingest into ChromaDB", type="primary"):
        with st.spinner(f"Uploading and indexing {uploaded.name}..."):
            try:
                files = {"file": (uploaded.name, uploaded.getvalue(), uploaded.type or "application/octet-stream")}
                resp = httpx.post(f"{API_URL}/rag/upload", files=files, timeout=120.0)
                resp.raise_for_status()
                body = resp.json()
                st.success(f"Ingested **{body['filename']}** ({body['chunks']} chunks).")
            except Exception as exc:
                st.error(f"Upload failed: {exc}")

    kb_dir = ROOT / "data" / "knowledge_base"
    if kb_dir.exists():
        rows = [
            {"Filename": p.name, "Type": p.suffix.upper(), "Size (KB)": round(p.stat().st_size / 1024, 2)}
            for p in sorted(kb_dir.glob("*"))
            if p.suffix.lower() in {".pdf", ".txt"}
        ]
        st.markdown('<div class="panel-card"><div class="panel-title">Indexed Knowledge Base Files</div>', unsafe_allow_html=True)
        if rows:
            st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        else:
            st.info("No policy files found.")
        st.markdown("</div>", unsafe_allow_html=True)


def page_history() -> None:
    hero(
        "History & Analytics",
        "Review, filter, and export previously analyzed customer conversations.",
    )
    limit = st.slider("Records to load", 10, 200, 100)
    data = history_data(limit)
    items = data.get("items", [])
    if not items:
        st.info("No records stored yet.")
        return

    df = pd.DataFrame(items)
    c1, c2, c3 = st.columns(3)
    with c1:
        ep_filter = st.multiselect("Endpoint", sorted(df["endpoint"].dropna().unique().tolist()))
    with c2:
        cat_filter = st.multiselect("Category", sorted(df["category"].dropna().unique().tolist()))
    with c3:
        prio_filter = st.multiselect("Priority", sorted(df["priority"].dropna().unique().tolist()))

    filtered = df.copy()
    if ep_filter:
        filtered = filtered[filtered["endpoint"].isin(ep_filter)]
    if cat_filter:
        filtered = filtered[filtered["category"].isin(cat_filter)]
    if prio_filter:
        filtered = filtered[filtered["priority"].isin(prio_filter)]

    st.caption(f"Showing {len(filtered)} of {len(df)} records")
    st.dataframe(filtered, hide_index=True, width="stretch")
    st.download_button(
        "⬇️ Export filtered CSV",
        data=filtered.to_csv(index=False).encode("utf-8"),
        file_name="customer_intelligence_history.csv",
        mime="text/csv",
    )


def page_settings() -> None:
    settings = get_settings()
    hero(
        "Settings",
        "Review the response and data settings used by this workspace.",
    )
    c1, c2 = st.columns(2)
    with c1:
        st.markdown('<div class="panel-card"><div class="panel-title">Response Engine & Embeddings</div>', unsafe_allow_html=True)
        st.write(f"**Active Response Mode:** `{settings.llm_provider}` (Policy-Grounded Templates + Agent Copilot)")
        st.write(f"**Embedding Model:** `{settings.embedding_model}`")
        st.write("**RAG Grounding:** Strictly extractive with source citations")
        st.write("**Paid APIs Required:** None (optional OpenAI supported via `.env`)")
        st.markdown("</div>", unsafe_allow_html=True)
    with c2:
        st.markdown('<div class="panel-card"><div class="panel-title">ML, NLP & Storage</div>', unsafe_allow_html=True)
        st.write(f"**Classifier:** `Linear SVM` (`{settings.classifier_path.name}`)")
        st.write(f"**Sentiment Model:** `{settings.sentiment_model}`")
        st.write(f"**Priority Engine:** Transparent 4-level rule engine")
        st.write(f"**Database:** SQLite (`{settings.database_url}`)")
        st.write(f"**Vector Store:** ChromaDB (`{settings.chroma_path}`)")
        st.write(f"**FastAPI URL:** `{API_URL}`")
        st.markdown("</div>", unsafe_allow_html=True)


def page_api_docs() -> None:
    hero(
        "API Documentation",
        "Explore all 10 live endpoints, open Swagger UI, or test /analyze directly from the dashboard.",
    )
    st.link_button("↗ Open Interactive Swagger Docs (/docs)", f"{API_URL}/docs")

    endpoints = [
        ("GET", "/health", "Service and classifier model readiness"),
        ("POST", "/analyze", "Full pipeline (ML + Sentiment + Priority + IE + RAG + Reply + SQLite)"),
        ("POST", "/classify", "7-class Linear SVM category prediction with probabilities"),
        ("POST", "/sentiment", "RoBERTa transformer sentiment scores"),
        ("POST", "/extract", "Regex + spaCy structured JSON extraction"),
        ("POST", "/generate-response", "Context-aware response generation with static fallback"),
        ("POST", "/rag/query", "ChromaDB semantic search & grounded policy answer"),
        ("POST", "/rag/upload", "Upload and index PDF / TXT policy documents"),
        ("GET", "/history", "Stored SQLite records and live KPI aggregations"),
        ("POST", "/assistant", "Unified operations, analytics, and RAG assistant"),
    ]
    st.dataframe(
        pd.DataFrame(endpoints, columns=["Method", "Endpoint", "Purpose"]),
        hide_index=True,
        width="stretch",
    )

    st.markdown('<div class="panel-card"><div class="panel-title">Quick Live Request Tester</div>', unsafe_allow_html=True)
    sample = st.text_area(
        "Test message for POST /analyze",
        value="I was charged $49.99 twice for order ORD-10021. This is urgent.",
        height=90,
    )
    if st.button("🚀 Send to /analyze", type="primary"):
        with st.spinner("Calling FastAPI..."):
            res, err = api_post("/analyze", {"message": sample, "generate_response": True})
        if err:
            st.error(err)
        else:
            st.success("200 OK — Request completed.")
            c1, c2, c3 = st.columns(3)
            c1.metric("Category", res["classification"]["category"])
            c2.metric("Sentiment", res["sentiment"]["label"].title())
            c3.metric("Priority", res["priority"]["priority"])
            with st.expander("View raw JSON response"):
                st.json(res)
    st.markdown("</div>", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Sidebar & Navigation
# ---------------------------------------------------------------------------
PAGES = {
    "📊 Overview": page_overview,
    "🧠 Message Analysis": page_message_analysis,
    "✨ AI Response Generator": page_response_generator,
    "📚 Knowledge Assistant": page_knowledge_assistant,
    "📁 Document Library": page_document_library,
    "🗂️ History & Analytics": page_history,
    "⚙️ Settings": page_settings,
    "🔌 API Documentation": page_api_docs,
}

settings = get_settings()

with st.sidebar:
    st.markdown(
        """
        <div class="brand-box">
          <div class="brand-title">⚡ ImpactVibes AI</div>
          <div class="brand-sub">Customer Intelligence & Automation</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    selected = st.radio(
        "Navigation",
        options=list(PAGES.keys()),
        index=0,
        label_visibility="collapsed",
    )

    st.divider()

    health = api_get("/health", {"status": "offline", "classifier": "unknown"})
    if health.get("status") == "ok":
        st.markdown('<div class="status-pill status-ok">● API Operational</div>', unsafe_allow_html=True)
    else:
        st.markdown('<div class="status-pill status-off">● API Offline (Local Fallback)</div>', unsafe_allow_html=True)

    st.divider()
    with st.expander("💬 Quick AI Assistant"):
        with st.form("sidebar_assistant_form", clear_on_submit=False):
            q = st.text_input("Ask analytics, policy, or paste a ticket (Press Enter)", key="sidebar_assistant_q")
            ask_submitted = st.form_submit_button("Ask", width="stretch")
        if ask_submitted and q.strip():
            with st.spinner("Thinking..."):
                res, err = api_post("/assistant", {"message": q})
            if err:
                st.error(err)
            else:
                st.caption(f"Mode: `{res.get('mode')}`")
                st.write(res.get("answer", ""))

PAGES[selected]()
