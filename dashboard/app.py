"""ThreatMesh — Intelligent Digital Patrolling & Cyber Threat Intelligence Dashboard."""
from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components

REPO_ROOT = Path(__file__).resolve().parents[1]
PROC_DIR = REPO_ROOT / "data" / "processed"
ART_DIR = REPO_ROOT / "artifacts"

st.set_page_config(
    page_title="ThreatMesh | Cyber Threat Intelligence",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom ThreatMesh Dark-Navy & Neon-Violet CSS
st.markdown(
    """
    <style>
    .stApp {
        background: radial-gradient(circle at top right, #1a103d 0%, #0b0d17 45%, #070811 100%);
        color: #e2e8f0;
    }
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #101326 0%, #0b0d17 100%);
        border-right: 1px solid rgba(139, 92, 246, 0.25);
    }
    .tm-card {
        background: rgba(19, 22, 41, 0.85);
        border: 1px solid rgba(139, 92, 246, 0.30);
        border-radius: 14px;
        padding: 18px 20px;
        box-shadow: 0 0 24px rgba(124, 58, 237, 0.12);
        margin-bottom: 14px;
    }
    .tm-glow {
        border: 1.5px solid #8b5cf6;
        box-shadow: 0 0 28px rgba(139, 92, 246, 0.28);
    }
    .tm-header {
        display: flex;
        justify-content: space-between;
        align-items: center;
        padding: 10px 18px;
        background: rgba(19, 22, 41, 0.9);
        border: 1px solid rgba(139, 92, 246, 0.35);
        border-radius: 12px;
        margin-bottom: 18px;
    }
    .tm-badge-crit {
        background: rgba(239, 68, 68, 0.2);
        color: #fca5a5;
        border: 1px solid #ef4444;
        padding: 3px 10px;
        border-radius: 999px;
        font-size: 12px;
        font-weight: 600;
    }
    .tm-badge-cand {
        background: rgba(139, 92, 246, 0.2);
        color: #c4b5fd;
        border: 1px solid #8b5cf6;
        padding: 3px 10px;
        border-radius: 999px;
        font-size: 12px;
        font-weight: 600;
    }
    .tm-step {
        background: rgba(30, 27, 75, 0.6);
        border: 1px solid rgba(139, 92, 246, 0.3);
        border-radius: 10px;
        padding: 10px;
        text-align: center;
        font-size: 13px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data
def load_data():
    df = pd.read_parquet(PROC_DIR / "unified.parquet")
    preds = pd.read_parquet(PROC_DIR / "predictions.parquet")
    risk = pd.read_parquet(PROC_DIR / "risk_scores.parquet")
    merged = df.merge(preds[["record_id", "is_threat", "anomaly_score"]], on="record_id").merge(
        risk[["record_id", "risk_score", "risk_tier", "factor_breakdown", "candidate_campaign_id", "pred_category"]],
        on="record_id",
    )
    campaigns = json.loads((ART_DIR / "graphs" / "campaigns.json").read_text(encoding="utf-8"))
    ranked_camps = pd.read_csv(ART_DIR / "reports" / "risk_ranked_campaigns.csv")
    trends = pd.read_parquet(ART_DIR / "trends.parquet")
    return merged, campaigns, ranked_camps, trends


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def make_risk_gauge(score: float, tier: str) -> go.Figure:
    color = "#ef4444" if score >= 80 else "#f59e0b" if score >= 60 else "#8b5cf6" if score >= 35 else "#10b981"
    fig = go.Figure(
        go.Pie(
            values=[score, max(0.0, 100.0 - score)],
            hole=0.74,
            marker_colors=[color, "rgba(255,255,255,0.08)"],
            textinfo="none",
            hoverinfo="skip",
            sort=False,
        )
    )
    fig.update_layout(
        showlegend=False,
        margin=dict(l=6, r=6, t=6, b=6),
        height=170,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        annotations=[
            dict(
                text=f"<b>{int(round(score))}</b><br><span style='font-size:11px;color:#94a3b8'>/100 • {tier}</span>",
                x=0.5,
                y=0.5,
                font=dict(size=24, color="#f8fafc"),
                showarrow=False,
            )
        ],
    )
    return fig


df, campaigns, ranked_camps, trends = load_data()
latency_m = load_json(ART_DIR / "metrics" / "latency.json")

# Top Header Bar
st.markdown(
    """
    <div class="tm-header">
        <div>
            <span style="font-size:20px;font-weight:700;color:#f8fafc;">🛡️ ThreatMesh</span>
            <span style="color:#94a3b8;margin-left:12px;font-size:14px;">Intelligent Digital Patrolling &amp; Cyber Threat Intelligence System</span>
        </div>
        <div>
            <span class="tm-badge-cand">Candidate Correlation Mode • Offline Safe</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# Sidebar Navigation
st.sidebar.markdown("### 🛡️ ThreatMesh")
page = st.sidebar.radio(
    "Navigation",
    [
        "🏠 Dashboard",
        "🔍 Analyze Content",
        "📡 Digital Patrolling",
        "🗂️ Campaign Analysis",
        "🕸️ Threat Graph",
        "📊 Risk Prioritisation",
        "📄 Reports & Dossier",
    ],
    label_visibility="collapsed",
)
st.sidebar.markdown("---")
st.sidebar.caption("All campaign clusters and anomaly scores are **Candidate** hypotheses for analyst investigation.")

if page == "🏠 Dashboard":
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Total Items", f"{len(df):,}")
    c2.metric("Flagged Threats", f"{int(df['is_threat'].sum()):,}")
    c3.metric("Candidate Campaigns", f"{len(campaigns):,}")
    c4.metric("Critical Alerts", f"{int((df['risk_tier'] == 'Critical').sum()):,}")
    c5.metric("Avg Latency", f"{latency_m.get('cache_on', {}).get('mean_ms', 0):.1f} ms")

    col1, col2 = st.columns(2)
    with col1:
        cat_counts = df[df["is_threat"] == 1]["pred_category"].value_counts().reset_index()
        cat_counts.columns = ["Category", "Count"]
        fig = px.bar(cat_counts, x="Category", y="Count", title="Threat Category Mix", color_discrete_sequence=["#8b5cf6"])
        fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font_color="#e2e8f0")
        st.plotly_chart(fig, use_container_width=True)
    with col2:
        mod_counts = df[df["is_threat"] == 1]["modality"].value_counts().reset_index()
        mod_counts.columns = ["Modality", "Count"]
        fig2 = px.pie(mod_counts, names="Modality", values="Count", title="Threat Modality Mix", hole=0.45)
        fig2.update_layout(paper_bgcolor="rgba(0,0,0,0)", font_color="#e2e8f0")
        st.plotly_chart(fig2, use_container_width=True)

elif page == "🔍 Analyze Content":
    st.markdown("### Analyze Digital Content")
    st.caption("Check any URL, message, or advertisement text for potential cyber threats and candidate campaign links.")

    tab_url, tab_txt, tab_ad = st.tabs(["🔗 URL Scanner", "📝 Text Analysis", "🖼️ Image / Video / Ad Scan"])
    with tab_url:
        u_in = st.text_input("Enter a URL (e.g., https://sbi-kyc-offer.xyz)", "https://www.g00gle.com/", key="url_input")
        t_in_url = st.text_input("Optional surrounding message", "Urgent: Verify your account immediately to avoid suspension.", key="url_msg_input")
        if st.button("🔍 Analyze URL", type="primary", key="btn_url"):
            st.session_state["active_url"] = u_in
            st.session_state["active_text"] = t_in_url
            st.session_state["active_qr"] = None
    with tab_txt:
        t_in = st.text_area("Paste SMS, email, or social post", "Congratulations! You won a $1000 Amazon Gift Card. Claim now at https://amzn-prize-claim.xyz", key="txt_input")
        if st.button("🔍 Analyze Text", type="primary", key="btn_txt"):
            urls = re.findall(r"https?://\S+", t_in)
            st.session_state["active_url"] = urls[0] if urls else ""
            st.session_state["active_text"] = t_in
            st.session_state["active_qr"] = None
    with tab_ad:
        ad_in = st.text_area("Paste Ad / Poster Copy (optional)", "Scan QR or visit https://msft-intern-hire.top for instant reward!", key="ad_input")
        media_file = st.file_uploader("Upload Ad Poster Image or Video (PNG/JPG/MP4/MOV) for QR Code Scan", type=["png", "jpg", "jpeg", "webp", "mp4", "mov", "avi"], key="ad_media")
        if st.button("🔍 Analyze Ad / Media", type="primary", key="btn_ad"):
            qr_payloads: list[str] = []
            if media_file is not None:
                import tempfile
                import cv2
                import numpy as np

                det = cv2.QRCodeDetector()
                suffix = Path(media_file.name).suffix.lower()
                if suffix in {".png", ".jpg", ".jpeg", ".webp"}:
                    file_bytes = np.asarray(bytearray(media_file.read()), dtype=np.uint8)
                    img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
                    if img is not None:
                        data, _, _ = det.detectAndDecode(img)
                        if data:
                            qr_payloads.append(data)
                else:
                    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                        tmp.write(media_file.read())
                        tmp_path = tmp.name
                    cap = cv2.VideoCapture(tmp_path)
                    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
                    step = max(1, total_frames // 15) if total_frames > 0 else 15
                    idx = 0
                    while cap.isOpened():
                        ret, frame = cap.read()
                        if not ret:
                            break
                        if idx % step == 0:
                            data, _, _ = det.detectAndDecode(frame)
                            if data and data not in qr_payloads:
                                qr_payloads.append(data)
                        idx += 1
                    cap.release()
            combined_text = f"{ad_in} {' '.join(qr_payloads)}".strip()
            urls = re.findall(r"https?://\S+", combined_text)
            st.session_state["active_url"] = urls[0] if urls else (qr_payloads[0] if qr_payloads else "")
            st.session_state["active_text"] = combined_text
            st.session_state["active_qr"] = qr_payloads if qr_payloads else ["No QR code detected in media"]

    st.markdown("#### How it Works?")
    s1, s2, s3, s4, s5 = st.columns(5)
    s1.markdown('<div class="tm-step"><b>1. Input Content</b><br>URL / Text / Ad</div>', unsafe_allow_html=True)
    s2.markdown('<div class="tm-step"><b>2. AI Detection</b><br>Phishing / Scam / Bot</div>', unsafe_allow_html=True)
    s3.markdown('<div class="tm-step"><b>3. Campaign Correlation</b><br>Finds related threats</div>', unsafe_allow_html=True)
    s4.markdown('<div class="tm-step"><b>4. Risk Scoring</b><br>0 – 100 Tier</div>', unsafe_allow_html=True)
    s5.markdown('<div class="tm-step"><b>5. Threat Report</b><br>Evidence + STIX</div>', unsafe_allow_html=True)

    active_url = st.session_state.get("active_url", "https://www.g00gle.com/")
    active_text = st.session_state.get("active_text", "Urgent: Verify your account immediately to avoid suspension.")
    if st.session_state.get("active_qr"):
        st.info(f"📷 **QR Scanner Output:** {', '.join(st.session_state['active_qr'])}")

    from src.pipeline.patrol import PatrolEngine

    res = PatrolEngine().score_item({"url": active_url, "raw_text": active_text, "asn": "AS14061", "domain_age_days": 12, "write_audit_log": True})
    risk_val = res["risk_score"]
    tier_lbl = res["risk_tier"]

    st.markdown("---")
    r_col1, r_col2, r_col3 = st.columns([1.6, 1.0, 1.2])
    with r_col1:
        badge_cls = "tm-badge-crit" if res["is_threat"] else "tm-badge-cand"
        status_txt = "⚠️ Threat Detected" if res["is_threat"] else "✅ Low Risk / Benign"
        st.markdown(
            f"""
            <div class="tm-card tm-glow">
                <span class="{badge_cls}">{status_txt}</span>
                <h3 style="margin-top:10px;color:#f8fafc;">{res['pred_category'].replace('_', ' ').title()}</h3>
                <p style="color:#cbd5e1;font-size:13px;">
                    <b>URL:</b> <code>{active_url or 'N/A'}</code><br>
                    <b>URL Model Prob:</b> {res['p_url']:.3f} | <b>Text Model Prob:</b> {res['p_text']:.3f}<br>
                    <b>Anomaly Score:</b> {res['anomaly_score']:.3f} (Candidate)
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with r_col2:
        st.plotly_chart(make_risk_gauge(risk_val, tier_lbl), use_container_width=True)
    with r_col3:
        st.markdown(
            f"""
            <div class="tm-card">
                <b style="color:#c4b5fd;">Detected Entities</b>
                <p style="font-size:13px;color:#cbd5e1;margin-top:8px;">
                    • <b>Category:</b> {res['pred_category']}<br>
                    • <b>URL Present:</b> {'Yes' if active_url else 'No'}<br>
                    • <b>Candidate Status:</b> Unconfirmed Hypothesis
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("#### 📋 Live Classification, Analysis & Risk Prioritisation Log")
    st.code(
        f"[{res['timestamp']}] INPUT url={res['url'] or 'N/A'} | text='{res['text_preview']}'\n"
        f"  -> URL_CLF_PROB={res['p_url']:.4f} | TEXT_CLF_PROB={res['p_text']:.4f} | ANOMALY_SCORE={res['anomaly_score']:.4f} (Candidate)\n"
        f"  -> FUSION_THREAT_SCORE={res['threat_score']:.4f} | IS_THREAT={res['is_threat']} | CATEGORY={res['pred_category']}\n"
        f"  -> RISK_SCORE={res['risk_score']}/100 | RISK_TIER={res['risk_tier']} | LOGGED=artifacts/logs/patrol_audit.jsonl",
        language="text",
    )
    audit_path = ART_DIR / "logs" / "patrol_audit.jsonl"
    if audit_path.exists():
        audit_rows = [json.loads(line) for line in audit_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        if audit_rows:
            st.markdown("#### Recent Audit Log History (`artifacts/logs/patrol_audit.jsonl`)")
            st.dataframe(pd.DataFrame(audit_rows).iloc[::-1].head(20), use_container_width=True)

    st.markdown("#### Similar Threats in Top Candidate Campaigns")
    st.dataframe(
        df[df["is_threat"] == 1][["record_id", "modality", "pred_category", "brand_target", "risk_score", "risk_tier", "candidate_campaign_id", "raw_text"]]
        .sort_values("risk_score", ascending=False)
        .head(8),
        use_container_width=True,
    )

elif page == "📡 Digital Patrolling":
    st.markdown("### Digital Patrolling — Live Simulated Feed")
    tier_f = st.multiselect("Filter by Risk Tier", ["Critical", "High", "Medium", "Low"], default=["Critical", "High"])
    cat_f = st.multiselect("Filter by Category", sorted(df["pred_category"].dropna().unique()), default=[])
    sub = df[df["is_threat"] == 1]
    if tier_f:
        sub = sub[sub["risk_tier"].isin(tier_f)]
    if cat_f:
        sub = sub[sub["pred_category"].isin(cat_f)]
    st.dataframe(
        sub[["record_id", "first_seen", "source_dataset", "modality", "pred_category", "brand_target", "risk_score", "risk_tier", "candidate_campaign_id"]]
        .sort_values("first_seen", ascending=False)
        .head(100),
        use_container_width=True,
    )

elif page == "🗂️ Campaign Analysis":
    st.markdown("### Candidate Campaign Analysis & Emerging Trends")
    st.dataframe(ranked_camps, use_container_width=True)
    fig_t = px.line(trends, x="week", y="count", color="pred_category", title="Weekly Threat Volume by Category")
    fig_t.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font_color="#e2e8f0")
    st.plotly_chart(fig_t, use_container_width=True)

elif page == "🕸️ Threat Graph":
    st.markdown("### Interactive Candidate Campaign Threat Graph")
    html_graph = ART_DIR / "graphs" / "campaigns_graph.html"
    if html_graph.exists():
        components.html(html_graph.read_text(encoding="utf-8"), height=660, scrolling=True)
    else:
        st.info("Graph HTML not found. Run `campaigns` stage first.")

elif page == "📊 Risk Prioritisation":
    st.markdown("### Prioritised Risk Queue (0–100)")
    top_r = df.sort_values("risk_score", ascending=False).head(30)
    st.dataframe(top_r[["record_id", "pred_category", "brand_target", "risk_score", "risk_tier", "candidate_campaign_id", "factor_breakdown"]], use_container_width=True)

elif page == "📄 Reports & Dossier":
    st.markdown("### Threat Intelligence Reports, STIX 2.1 & Model Metrics")
    rep_dir = ART_DIR / "reports"
    cols = st.columns(3)
    for idx, f in enumerate(sorted(rep_dir.glob("*.html"))):
        cols[idx % 3].download_button(f"📥 {f.name}", f.read_bytes(), file_name=f.name, mime="text/html")
    stix_p = ART_DIR / "stix" / "bundle.json"
    if stix_p.exists():
        st.download_button("📥 Download STIX 2.1 Bundle (bundle.json)", stix_p.read_bytes(), file_name="bundle.json", mime="application/json")
    st.markdown("---")
    st.markdown("#### Consolidated Model & System Metrics")
    st.json(load_json(ART_DIR / "metrics" / "summary.json"))
