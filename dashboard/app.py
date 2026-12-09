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

st.set_page_config(page_title="ThreatMesh | CTI & Campaign Discovery", page_icon="🛡️", layout="wide")

# Custom ThreatMesh Dark-Purple Cyber Theme CSS
st.markdown(
    """
    <style>
    .stApp { background-color: #090d16; color: #e2e8f0; }
    section[data-testid="stSidebar"] { background-color: #0d1220; border-right: 1px solid #2e1d54; }
    .tm-header {
        display: flex; align-items: center; justify-content: space-between;
        padding: 12px 20px; border-radius: 12px; margin-bottom: 16px;
        background: linear-gradient(90deg, #111827 0%, #1a1033 100%);
        border: 1px solid #6d28d9; box-shadow: 0 0 18px rgba(124, 58, 237, 0.25);
    }
    .tm-card {
        background: #111827; border: 1px solid #2e1d54; border-radius: 12px;
        padding: 16px; margin-bottom: 12px;
    }
    .tm-hero-box {
        background: linear-gradient(135deg, #111827 0%, #17102a 100%);
        border: 1.5px solid #7c3aed; border-radius: 14px; padding: 18px;
        box-shadow: 0 0 22px rgba(139, 92, 246, 0.22); margin-bottom: 14px;
    }
    .tm-step {
        background: #161b2e; border: 1px solid #3b2670; border-radius: 10px;
        padding: 10px; text-align: center; font-size: 0.85rem;
    }
    .tm-badge-crit { background: #dc2626; color: #fff; padding: 3px 10px; border-radius: 6px; font-weight: 700; font-size: 0.8rem; }
    .tm-badge-high { background: #ea580c; color: #fff; padding: 3px 10px; border-radius: 6px; font-weight: 700; font-size: 0.8rem; }
    .tm-badge-med { background: #d97706; color: #fff; padding: 3px 10px; border-radius: 6px; font-weight: 700; font-size: 0.8rem; }
    .tm-badge-low { background: #059669; color: #fff; padding: 3px 10px; border-radius: 6px; font-weight: 700; font-size: 0.8rem; }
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


def risk_gauge(score: float, tier: str) -> go.Figure:
    color = "#ef4444" if score >= 80 else "#f97316" if score >= 60 else "#eab308" if score >= 35 else "#22c55e"
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=score,
            number={"suffix": "/100", "font": {"size": 28, "color": "#f8fafc"}},
            title={"text": f"Risk Score ({tier})", "font": {"size": 14, "color": "#cbd5e1"}},
            gauge={
                "axis": {"range": [0, 100], "tickcolor": "#475569"},
                "bar": {"color": color},
                "bgcolor": "#1e293b",
                "borderwidth": 0,
            },
        )
    )
    fig.update_layout(height=210, margin=dict(l=15, r=15, t=40, b=10), paper_bgcolor="rgba(0,0,0,0)")
    return fig


df, campaigns, ranked_camps, trends = load_data()
latency_m = load_json(ART_DIR / "metrics" / "latency.json")

# Top Header
h_col1, h_col2 = st.columns([3, 1.3])
with h_col1:
    st.markdown(
        """
        <div class="tm-header">
            <div>
                <span style="font-size:1.35rem;font-weight:800;color:#f8fafc;">🛡️ ThreatMesh</span>
                <span style="color:#94a3b8;margin-left:12px;">Intelligent Digital Patrolling &amp; Cyber Threat Intelligence System</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
with h_col2:
    global_q = st.text_input("Search", placeholder="Search campaign, domain, URL...", label_visibility="collapsed")

# Sidebar Navigation
st.sidebar.markdown("### 🛡️ ThreatMesh")
page = st.sidebar.radio(
    "Navigation",
    [
        "Analyze Content",
        "Dashboard",
        "Digital Patrolling",
        "Campaign Analysis",
        "Threat Graph",
        "Risk Prioritisation",
        "Reports & Dossier",
    ],
    index=0,
)
st.sidebar.markdown("---")
st.sidebar.caption("All campaign clusters & anomalies are **Candidate** hypotheses for investigation.")

if global_q:
    q_low = global_q.lower()
    hits = df[
        df["url"].fillna("").str.lower().str.contains(q_low, regex=False)
        | df["domain"].fillna("").str.lower().str.contains(q_low, regex=False)
        | df["candidate_campaign_id"].fillna("").str.lower().str.contains(q_low, regex=False)
    ].head(25)
    st.info(f"Global search matches for `{global_q}`: {len(hits)} shown")
    st.dataframe(hits[["record_id", "modality", "pred_category", "domain", "risk_score", "risk_tier", "candidate_campaign_id"]], use_container_width=True)

if page == "Analyze Content":
    st.markdown('<div class="tm-hero-box"><h3>🎯 Analyze Digital Content</h3><p style="color:#94a3b8;margin-bottom:8px;">Check any URL, message, advertisement or image text for potential cyber threats and candidate campaign links.</p>', unsafe_allow_html=True)
    tab_url, tab_txt, tab_img = st.tabs(["🔗 URL Scanner", "📄 Text Analysis", "🖼️ Image / Ad Scan"])

    with tab_url:
        u_in = st.text_input("Enter a URL", value="https://paypal-secure-verify.xyz/auth/login", key="u_scan")
        analyze_u = st.button("🔍 Analyze URL", type="primary")
    with tab_txt:
        t_in = st.text_area("Paste message / SMS / ad text", value="Urgent: Your PayPal account has been suspended. Verify immediately at https://paypal-secure-verify.xyz/auth/login", key="t_scan")
        analyze_t = st.button("🔍 Analyze Text", type="primary")
    with tab_img:
        img_file = st.file_uploader("Upload Ad / Screenshot (PNG/JPG)", type=["png", "jpg", "jpeg"])
        img_caption = st.text_input("Ad text / OCR snippet (optional)", value="SBI Reward: Update your KYC now to claim ₹5,000")
        analyze_i = st.button("🔍 Analyze Ad", type="primary")
    st.markdown("</div>", unsafe_allow_html=True)

    # How it Works 5-step pipeline bar
    s1, s2, s3, s4, s5 = st.columns(5)
    s1.markdown('<div class="tm-step"><b>1. Input Content</b><br><span style="color:#94a3b8;">URL / Text / Image</span></div>', unsafe_allow_html=True)
    s2.markdown('<div class="tm-step"><b>2. AI Detection</b><br><span style="color:#94a3b8;">Phishing / Scam / Bot</span></div>', unsafe_allow_html=True)
    s3.markdown('<div class="tm-step"><b>3. Campaign Correlation</b><br><span style="color:#94a3b8;">Candidate Clustering</span></div>', unsafe_allow_html=True)
    s4.markdown('<div class="tm-step"><b>4. Risk Scoring</b><br><span style="color:#94a3b8;">0 – 100 Prioritisation</span></div>', unsafe_allow_html=True)
    s5.markdown('<div class="tm-step"><b>5. Threat Report</b><br><span style="color:#94a3b8;">Evidence + STIX 2.1</span></div>', unsafe_allow_html=True)

    run_scan = analyze_u or analyze_t or analyze_i
    scan_url = u_in if analyze_u else ""
    scan_txt = t_in if analyze_t else (img_caption if analyze_i else f"Security alert for {u_in}")

    if run_scan or True:
        from src.pipeline.patrol import PatrolEngine

        res = PatrolEngine().score_item({"url": scan_url or u_in, "raw_text": scan_txt, "asn": "AS14061", "domain_age_days": 12})
        risk_val = round(res["threat_score"] * 100, 1)
        tier = "Critical" if risk_val >= 80 else "High" if risk_val >= 60 else "Medium" if risk_val >= 35 else "Low"
        badge_cls = "tm-badge-crit" if tier == "Critical" else "tm-badge-high" if tier == "High" else "tm-badge-med" if tier == "Medium" else "tm-badge-low"

        st.markdown("### ✅ Analysis Result")
        r1, r2, r3 = st.columns([1.4, 1.0, 1.2])
        with r1:
            st.markdown(
                f"""
                <div class="tm-card">
                    <span class="{badge_cls}">{'⚠️ Threat Detected' if res['is_threat'] else '✅ Low Risk'}</span>
                    <h4 style="margin-top:10px;">Category: {res['pred_category']}</h4>
                    <p style="color:#94a3b8;font-size:0.9rem;">
                        <b>URL:</b> <code>{scan_url or u_in}</code><br>
                        <b>URL Model Prob:</b> {res['p_url']:.3f} | <b>Text Model Prob:</b> {res['p_text']:.3f}<br>
                        <b>Anomaly Score:</b> {res['anomaly_score']:.3f} (candidate)
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with r2:
            st.plotly_chart(risk_gauge(risk_val, tier), use_container_width=True)
        with r3:
            domains = re.findall(r"https?://([^/]+)", scan_url or u_in)
            st.markdown(
                f"""
                <div class="tm-card">
                    <h5>Detected Entities</h5>
                    <p style="font-size:0.88rem;color:#cbd5e1;">
                        🌐 <b>Domain:</b> {domains[0] if domains else 'N/A'}<br>
                        🏷️ <b>Predicted Class:</b> {res['pred_category']}<br>
                        🔗 <b>Candidate Match:</b> {ranked_camps.iloc[0]['candidate_campaign_id'] if len(ranked_camps) else 'None'}
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )

        # Bottom row: Related Campaign + Similar Threats
        b1, b2 = st.columns([1, 1.5])
        with b1:
            st.markdown("#### 🕸️ Related Candidate Campaign")
            if campaigns:
                c0 = campaigns[0]
                st.markdown(
                    f"""
                    <div class="tm-card">
                        <b>{c0['candidate_campaign_id']}</b> (Candidate)<br>
                        <span style="color:#94a3b8;">Size: {c0['size']} items | Signals: {', '.join(c0['signals_fired'])}</span>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
        with b2:
            st.markdown("#### 📋 Similar Threats in Top Candidate Campaign")
            top_sim = df[df["candidate_campaign_id"].notna()].sort_values("risk_score", ascending=False).head(5)
            st.dataframe(top_sim[["modality", "pred_category", "risk_score", "risk_tier", "first_seen"]], use_container_width=True)

elif page == "Dashboard":
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Total Items", f"{len(df):,}")
    c2.metric("Flagged Threats", f"{int(df['is_threat'].sum()):,}")
    c3.metric("Candidate Campaigns", f"{len(campaigns):,}")
    c4.metric("Critical Alerts", f"{int((df['risk_tier'] == 'Critical').sum()):,}")
    c5.metric("Avg Latency", f"{latency_m.get('cache_on', {}).get('mean_ms', 0.0):.1f} ms")

    col1, col2 = st.columns(2)
    with col1:
        cat_counts = df[df["is_threat"] == 1]["pred_category"].value_counts().reset_index()
        cat_counts.columns = ["Category", "Count"]
        st.plotly_chart(px.bar(cat_counts, x="Category", y="Count", title="Threat Category Mix", template="plotly_dark"), use_container_width=True)
    with col2:
        mod_counts = df[df["is_threat"] == 1]["modality"].value_counts().reset_index()
        mod_counts.columns = ["Modality", "Count"]
        st.plotly_chart(px.pie(mod_counts, names="Modality", values="Count", title="Threat Modality Mix", template="plotly_dark"), use_container_width=True)
    st.plotly_chart(px.line(trends, x="week", y="count", color="pred_category", title="Weekly Threat Volume Trends", template="plotly_dark"), use_container_width=True)

elif page == "Digital Patrolling":
    st.subheader("📡 Digital Patrolling Feed (Simulated)")
    tier_f = st.multiselect("Risk Tier", ["Critical", "High", "Medium", "Low"], default=["Critical", "High"])
    sub = df[df["is_threat"] == 1]
    if tier_f:
        sub = sub[sub["risk_tier"].isin(tier_f)]
    st.dataframe(sub[["record_id", "first_seen", "source_dataset", "modality", "pred_category", "brand_target", "risk_score", "risk_tier", "candidate_campaign_id"]].head(100), use_container_width=True)

elif page == "Campaign Analysis":
    st.subheader("🧩 Candidate Campaign Analysis")
    st.dataframe(ranked_camps, use_container_width=True)
    if campaigns:
        cid_sel = st.selectbox("Inspect Candidate Campaign", ranked_camps["candidate_campaign_id"].tolist())
        st.json(next((c for c in campaigns if c["candidate_campaign_id"] == cid_sel), {}))

elif page == "Threat Graph":
    st.subheader("🕸️ Interactive Entity & Candidate Campaign Graph")
    html_graph = ART_DIR / "graphs" / "campaigns_graph.html"
    if html_graph.exists():
        components.html(html_graph.read_text(encoding="utf-8"), height=660, scrolling=True)

elif page == "Risk Prioritisation":
    st.subheader("📊 Risk Prioritisation Queue")
    top_r = df.sort_values("risk_score", ascending=False).head(30)
    st.dataframe(top_r[["record_id", "pred_category", "brand_target", "risk_score", "risk_tier", "factor_breakdown"]], use_container_width=True)

elif page == "Reports & Dossier":
    st.subheader("📑 CTI Reports, STIX 2.1 Bundle & Model Metrics")
    rep_dir = ART_DIR / "reports"
    for f in sorted(rep_dir.glob("*.html")):
        st.download_button(f"Download {f.name}", f.read_bytes(), file_name=f.name, mime="text/html")
    stix_p = ART_DIR / "stix" / "bundle.json"
    if stix_p.exists():
        st.download_button("Download STIX 2.1 Bundle (bundle.json)", stix_p.read_bytes(), file_name="bundle.json", mime="application/json")
    st.markdown("### Model & System Metrics")
    for name in ["threat_identification.json", "url_clf.json", "text_clf.json", "campaign_correlation.json", "risk_ranking.json", "latency.json"]:
        with st.expander(name):
            st.json(load_json(ART_DIR / "metrics" / name))
