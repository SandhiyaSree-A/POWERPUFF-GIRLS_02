"""NetworkX entity graph builder + GraphML & PyVis HTML export."""
from __future__ import annotations

from pathlib import Path

import networkx as nx
import pandas as pd


def build_entity_graph(
    df: pd.DataFrame,
    sim_pairs: list[tuple[int, int, float]],
) -> nx.Graph:
    """Build heterogeneous CTI entity graph with evidence strings on edges."""
    G = nx.Graph()
    rec_ids = df["record_id"].tolist()

    for idx, row in df.iterrows():
        rid = row["record_id"]
        G.add_node(
            rid,
            ntype="record",
            modality=str(row.get("modality", "")),
            category=str(row.get("label_category", "")),
            source=str(row.get("source_dataset", "")),
        )
        for col, prefix, edge_type in [
            ("asn", "asn:", "shares_infra"),
            ("nameserver", "ns:", "shares_infra"),
            ("brand_target", "brand:", "targets_brand"),
            ("shared_by_account", "acct:", "shared_by"),
        ]:
            val = row.get(col)
            if pd.notna(val) and str(val).strip():
                node_id = f"{prefix}{val}"
                if not G.has_node(node_id):
                    G.add_node(node_id, ntype=prefix.rstrip(":"))
                G.add_edge(rid, node_id, etype=edge_type, weight=1.0, evidence=f"{col}={val}")

    for i, j, sim in sim_pairs:
        G.add_edge(
            rec_ids[i],
            rec_ids[j],
            etype="similar_content",
            weight=float(sim),
            evidence=f"sbert_cosine={sim:.3f}",
        )
    return G


def export_graph(G: nx.Graph, graphml_path: Path, html_path: Path, max_html_nodes: int = 350) -> None:
    """Export GraphML (full) and interactive PyVis HTML (bounded for browser responsiveness)."""
    graphml_path.parent.mkdir(parents=True, exist_ok=True)
    nx.write_graphml(G, graphml_path)

    try:
        from pyvis.network import Network

        sub_nodes = list(G.nodes())[:max_html_nodes]
        H = G.subgraph(sub_nodes).copy()
        net = Network(height="650px", width="100%", bgcolor="#0e1117", font_color="#fafafa")
        color_map = {
            "record": "#ff4b4b",
            "asn": "#1f77b4",
            "ns": "#2ca02c",
            "brand": "#ff7f0e",
            "acct": "#9467bd",
        }
        for n, data in H.nodes(data=True):
            ntype = data.get("ntype", "record")
            net.add_node(str(n), label=str(n)[:24], color=color_map.get(ntype, "#aaaaaa"), title=str(data))
        for u, v, data in H.edges(data=True):
            net.add_edge(str(u), str(v), title=str(data.get("evidence", "")))
        net.save_graph(str(html_path))
    except Exception:
        html_path.write_text("<html><body><p>PyVis HTML export unavailable.</p></body></html>", encoding="utf-8")
