"""Interactive CTI & Candidate Campaign Discovery Dashboard (Streamlit)."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st
import streamlit.components.v1 as components

REPO_ROOT = Path(__file__).resolve().parents[1]
PROC_DIR = REPO_ROOT / "data" / "processed"
ART_DIR = REPO_ROOT / "artifacts"

st.set_page_config(page_title="CTI Campaign Discovery", page_icon="🛡️", layout="wide")
st.title("🛡️ AI-Powered Cyber Threat Intelligence & Candidate Campaign Discovery")
st.caption("All campaign clusters and anomaly detections are **Candidate** hypotheses for investigation, not confirmed attribution.")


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


df, campaigns, ranked_camps, trends = load_data()
latency_m = load_json(ART_DIR / "metrics" / "latency.json")

page = st.sidebar.radio(
    "Navigation",
    [
        "1. Overview",
        "2. Live Patrol",
        "3. Threat Explorer",
        "4. Campaign Explorer",
        "5. Trends",
        "6. Risk Ranking",
        "7. Reports & STIX",
        "8. Model Performance",
    ],
)

if page == "1. Overview":
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Total Items", f"{len(df):,}")
    c2.metric("Flagged Threats", f"{int(df['is_threat'].sum()):,}")
    c3.metric("Candidate Campaigns", f"{len(campaigns):,}")
    c4.metric("Critical Alerts", f"{int((df['risk_tier'] == 'Critical').sum()):,}")
    avg_lat = latency_m.get("cache_on", {}).get("mean_ms", 0.0)
    c5.metric("Avg Latency (ms)", f"{avg_lat:.2f} ms")

    col1, col2 = st.columns(2)
    with col1:
        cat_counts = df[df["is_threat"] == 1]["pred_category"].value_counts().reset_index()
        cat_counts.columns = ["Category", "Count"]
        st.plotly_chart(px.bar(cat_counts, x="Category", y="Count", title="Threat Category Mix (Items)"), use_container_width=True)
    with col2:
        mod_counts = df[df["is_threat"] == 1]["modality"].value_counts().reset_index()
        mod_counts.columns = ["Modality", "Count"]
        st.plotly_chart(px.pie(mod_counts, names="Modality", values="Count", title="Threat Modality Mix"), use_container_width=True)

elif page == "2. Live Patrol":
    st.subheader("Simulated Live Patrol Feed")
    tier_f = st.multiselect("Risk Tier", ["Critical", "High", "Medium", "Low"], default=["Critical", "High"])
    cat_f = st.multiselect("Category", sorted(df["pred_category"].dropna().unique()), default=[])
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

elif page == "3. Threat Explorer":
    st.subheader("Live URL / Message Scorer")
    with st.form("live_score"):
        u_in = st.text_input("URL (optional)", "https://paypal-secure-verify.xyz/login")
        t_in = st.text_area("Message / Ad Text", "Urgent: Your PayPal account is suspended. Verify immediately!")
        submitted = st.form_submit_button("Score Item")
    if submitted:
        from src.pipeline.patrol import PatrolEngine

        res = PatrolEngine().score_item({"url": u_in, "raw_text": t_in, "asn": "AS14061", "domain_age_days": 10})
        st.json(res)
    st.subheader("Top Flagged Threats")
    st.dataframe(
        df[df["is_threat"] == 1]
        .sort_values("risk_score", ascending=False)[["record_id", "source_dataset", "modality", "pred_category", "risk_score", "risk_tier", "raw_text"]]
        .head(50),
        use_container_width=True,
    )

elif page == "4. Campaign Explorer":
    st.subheader("Candidate Campaigns (Sorted by Risk)")
    st.dataframe(ranked_camps, use_container_width=True)
    if campaigns:
        cid_sel = st.selectbox("Inspect Candidate Campaign", ranked_camps["candidate_campaign_id"].tolist())
        camp_obj = next((c for c in campaigns if c["candidate_campaign_id"] == cid_sel), None)
        if camp_obj:
            st.json(camp_obj)
    html_graph = ART_DIR / "graphs" / "campaigns_graph.html"
    if html_graph.exists():
        st.subheader("Interactive Entity Graph (Sample)")
        components.html(html_graph.read_text(encoding="utf-8"), height=620, scrolling=True)

elif page == "5. Trends":
    st.subheader("Emerging Threat Trends")
    st.plotly_chart(px.line(trends, x="week", y="count", color="pred_category", title="Weekly Threat Volume by Category"), use_container_width=True)
    em = load_json(ART_DIR / "metrics" / "emerging.json")
    st.json(em)

elif page == "6. Risk Ranking":
    st.subheader("Prioritised Risk Queue")
    top_r = df.sort_values("risk_score", ascending=False).head(30)
    st.dataframe(top_r[["record_id", "pred_category", "brand_target", "risk_score", "risk_tier", "factor_breakdown"]], use_container_width=True)

elif page == "7. Reports & STIX":
    st.subheader("Generated CTI Reports & STIX 2.1 Bundle")
    rep_dir = ART_DIR / "reports"
    for f in sorted(rep_dir.glob("*.html")):
        st.download_button(f"Download {f.name}", f.read_bytes(), file_name=f.name, mime="text/html")
    stix_p = ART_DIR / "stix" / "bundle.json"
    if stix_p.exists():
        st.download_button("Download STIX 2.1 Bundle (bundle.json)", stix_p.read_bytes(), file_name="bundle.json", mime="application/json")

elif page == "8. Model Performance":
    st.subheader("Consolidated Model & System Metrics")
    for name in ["url_clf.json", "text_clf.json", "social_clf.json", "anomaly.json", "threat_identification.json", "campaign_correlation.json", "risk_ranking.json", "latency.json"]:
        st.markdown(f"**{name}**")
        st.json(load_json(ART_DIR / "metrics" / name))
