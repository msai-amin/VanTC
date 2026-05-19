#!/usr/bin/env python3
"""
ProcureIQ -- Production & Procurement Risk Dashboard
=====================================================
Streamlit dashboard that provides real-time visibility into production schedule
adherence and procurement risk across the factory floor.

Four views:
  1. Work Center Utilization Heatmap -- OEE and current delay by department
  2. Work Order Risk Scatter         -- predicted delay vs due date
  3. Procurement Risk Table          -- late / at-risk POs with affected WOs
  4. Cone of Uncertainty             -- per-WO delay prediction across routing

Usage:
    streamlit run dashboard.py
"""

from __future__ import annotations

import logging
import time
from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from neo4j import GraphDatabase

import config

log = logging.getLogger("procureiq.dashboard")

# =============================================================================
# Page config
# =============================================================================
st.set_page_config(
    page_title="ProcureIQ — Production & Procurement Risk",
    page_icon="🏭",
    layout="wide",
)

# =============================================================================
# Neo4j connection (cached per session)
# =============================================================================
@st.cache_resource
def get_driver():
    return GraphDatabase.driver(
        config.NEO4J_URI,
        auth=(config.NEO4J_USER, config.NEO4J_PASSWORD),
    )


# =============================================================================
# Model (cached per session)
# =============================================================================
@st.cache_resource
def load_model():
    """Load the trained ProductionRiskPredictor checkpoint if available."""
    if not config.CHECKPOINT_PATH.exists():
        return None
    try:
        import torch
        from model_gnn import ProductionRiskPredictor
        checkpoint = torch.load(config.CHECKPOINT_PATH, map_location="cpu", weights_only=False)
        cfg = checkpoint["config"]
        model = ProductionRiskPredictor(
            in_channels=cfg["in_channels"],
            hidden_dim=cfg["hidden_dim"],
            periods=cfg["periods"],
            horizon=cfg["horizon"],
        )
        model.load_state_dict(checkpoint["model_state_dict"])
        model.eval()
        return model
    except Exception as exc:
        log.warning("Could not load model checkpoint: %s", exc)
        return None


# =============================================================================
# Data queries
# =============================================================================
def query_work_center_summary(driver) -> pd.DataFrame:
    """Latest utilization and avg delay per work center."""
    with driver.session() as session:
        result = session.run(
            """
            MATCH (wc:WorkCenter)
            OPTIONAL MATCH (wc)<-[:AT_WORK_CENTER]-(evt:WorkOrderEvent)
            WITH wc,
                 count(evt)              AS event_count,
                 avg(evt.delay_minutes)  AS avg_delay,
                 avg(evt.utilization)    AS avg_utilization,
                 max(evt.timestamp)      AS last_seen
            RETURN wc.id         AS wc_id,
                   wc.name       AS name,
                   wc.type       AS type,
                   wc.department AS department,
                   event_count,
                   coalesce(avg_delay, 0)       AS avg_delay,
                   coalesce(avg_utilization, 0) AS avg_utilization,
                   last_seen
            ORDER BY wc.id
            """
        )
        rows = [dict(r) for r in result]
    return pd.DataFrame(rows) if rows else pd.DataFrame()


def query_work_orders_at_risk(driver) -> pd.DataFrame:
    """Work orders with events in the last hour, sorted by max delay."""
    cutoff = int(time.time()) - 3600
    with driver.session() as session:
        result = session.run(
            """
            MATCH (wo:WorkOrder)-[:HAS_EVENT]->(evt:WorkOrderEvent)
            WHERE evt.timestamp >= $cutoff
            WITH wo,
                 max(evt.delay_minutes) AS max_delay,
                 count(evt)             AS event_count,
                 collect(DISTINCT evt.work_center_id)[0..3] AS affected_wcs
            RETURN wo.id         AS wo_id,
                   wo.product_id AS product_id,
                   wo.quantity   AS quantity,
                   wo.due_date   AS due_date,
                   wo.priority   AS priority,
                   wo.status     AS status,
                   max_delay,
                   event_count,
                   affected_wcs
            ORDER BY max_delay DESC
            LIMIT 100
            """,
            {"cutoff": cutoff},
        )
        rows = [dict(r) for r in result]
    return pd.DataFrame(rows) if rows else pd.DataFrame()


def query_procurement_risks(driver) -> pd.DataFrame:
    """Top late / at-risk purchase orders with their impact on work orders."""
    with driver.session() as session:
        result = session.run(
            """
            MATCH (po:PurchaseOrder)-[:FROM]->(s:Supplier),
                  (po)-[:PROCURES]->(m:Material)
            WHERE po.status IN ['LATE', 'AT_RISK']
            OPTIONAL MATCH (m)<-[:CONSUMES]-(wo:WorkOrder)
            WITH po, s, m,
                 count(DISTINCT wo) AS affected_wo_count
            RETURN po.id            AS po_id,
                   po.status        AS status,
                   po.delay_days    AS delay_days,
                   po.promised_date AS promised_date,
                   po.actual_date   AS actual_date,
                   po.quantity      AS quantity,
                   s.name           AS supplier,
                   s.reliability_score AS reliability,
                   m.name           AS material,
                   m.type           AS material_type,
                   affected_wo_count
            ORDER BY po.delay_days DESC
            LIMIT 20
            """
        )
        rows = [dict(r) for r in result]
    return pd.DataFrame(rows) if rows else pd.DataFrame()


def query_work_order_routing(driver, wo_id: str) -> tuple[list[dict], list[dict]]:
    """Return the routing steps and delay events for a specific work order."""
    with driver.session() as session:
        events_result = session.run(
            """
            MATCH (wo:WorkOrder {id: $wo_id})-[:HAS_EVENT]->(evt:WorkOrderEvent)
                  -[:AT_WORK_CENTER]->(wc:WorkCenter)
            RETURN wc.id          AS wc_id,
                   wc.name        AS wc_name,
                   evt.timestamp  AS ts,
                   evt.delay_minutes AS delay,
                   evt.event_type AS event_type,
                   evt.utilization AS utilization
            ORDER BY evt.timestamp
            """,
            {"wo_id": wo_id},
        )
        events = [dict(r) for r in events_result]

        visited = {e["wc_id"] for e in events}
        routing_result = session.run(
            """
            MATCH (wo:WorkOrder {id: $wo_id})-[:HAS_EVENT]->(:WorkOrderEvent)
                  -[:AT_WORK_CENTER]->(wc:WorkCenter)-[:ROUTES_TO*1..5]->(next:WorkCenter)
            WHERE NOT next.id IN $visited
            RETURN DISTINCT next.id AS wc_id, next.name AS wc_name
            LIMIT 10
            """,
            {"wo_id": wo_id, "visited": list(visited)},
        )
        remaining = [dict(r) for r in routing_result]

    return events, remaining


def query_kpis(driver) -> dict[str, Any]:
    """Compute headline KPIs for the sidebar."""
    cutoff = int(time.time()) - 3600
    with driver.session() as session:
        r = session.run(
            """
            MATCH (wo:WorkOrder)-[:HAS_EVENT]->(evt:WorkOrderEvent)
            WHERE evt.timestamp >= $cutoff
            WITH count(DISTINCT wo) AS active_wos,
                 sum(CASE WHEN evt.delay_minutes > 30 THEN 1 ELSE 0 END) AS at_risk_events
            RETURN active_wos, at_risk_events
            """,
            {"cutoff": cutoff},
        ).single()
        active_wos = r["active_wos"] if r else 0
        at_risk = r["at_risk_events"] if r else 0

        late_po = session.run(
            "MATCH (po:PurchaseOrder) WHERE po.status IN ['LATE', 'AT_RISK'] RETURN count(po) AS n"
        ).single()
        late_pos = late_po["n"] if late_po else 0

        otif = session.run(
            """
            MATCH (wo:WorkOrder)
            WHERE wo.status = 'COMPLETED'
            WITH count(wo) AS total,
                 sum(CASE WHEN wo.status = 'COMPLETED' THEN 1 ELSE 0 END) AS on_time
            RETURN CASE WHEN total > 0 THEN toFloat(on_time) / total ELSE 0 END AS otif
            """
        ).single()
        otif_val = round((otif["otif"] if otif else 0.0) * 100, 1)

    return {
        "active_wos": active_wos,
        "at_risk_events": at_risk,
        "late_pos": late_pos,
        "otif_pct": otif_val,
    }


# =============================================================================
# GNN inference helper
# =============================================================================
def predict_downstream_delays(
    model, driver, wc_ids: list[str]
) -> dict[str, tuple[float, float]]:
    """
    Run inference for a list of work center IDs.
    Returns {wc_id: (mean_delay_minutes, variance)}.
    Falls back to historical averages when the model is unavailable.
    """
    if model is None:
        with driver.session() as session:
            result = session.run(
                """
                MATCH (wc:WorkCenter)<-[:AT_WORK_CENTER]-(evt:WorkOrderEvent)
                WHERE wc.id IN $ids
                RETURN wc.id AS wc_id,
                       avg(evt.delay_minutes) AS mean,
                       stdev(evt.delay_minutes) AS stddev
                """,
                {"ids": wc_ids},
            )
            return {
                r["wc_id"]: (r["mean"] or 0.0, (r["stddev"] or 5.0) ** 2)
                for r in result
            }

    try:
        import torch
        feature_dim = config.IN_CHANNELS
        periods = config.PERIODS
        n = len(wc_ids)
        x = torch.zeros(n, feature_dim, periods)

        with driver.session() as session:
            for i, wc_id in enumerate(wc_ids):
                result = session.run(
                    """
                    MATCH (wc:WorkCenter {id: $wc_id})<-[:AT_WORK_CENTER]-(evt:WorkOrderEvent)
                    RETURN evt.delay_minutes AS delay
                    ORDER BY evt.timestamp DESC LIMIT $periods
                    """,
                    {"wc_id": wc_id, "periods": periods},
                )
                delays = [r["delay"] or 0.0 for r in result]
                delays = (delays + [0.0] * periods)[:periods]
                x[i, config.FASTRP_DIM, :] = torch.tensor(delays[::-1], dtype=torch.float32)

        edge_index = torch.zeros(2, 0, dtype=torch.long)
        with torch.no_grad():
            mean, log_var, _ = model(x, edge_index)
        mean_np = mean.squeeze(-1).numpy()
        var_np = torch.exp(log_var).squeeze(-1).numpy()
        return {wc_id: (float(mean_np[i]), float(var_np[i])) for i, wc_id in enumerate(wc_ids)}

    except Exception as exc:
        log.warning("GNN inference failed: %s", exc)
        return {wc_id: (0.0, 1.0) for wc_id in wc_ids}


# =============================================================================
# Layout helpers
# =============================================================================
def render_kpi_sidebar(kpis: dict[str, Any]) -> None:
    with st.sidebar:
        st.title("🏭 ProcureIQ")
        st.caption("Production & Procurement Risk Intelligence")
        st.divider()
        st.metric("Active Work Orders (1h)", kpis["active_wos"])
        st.metric("At-Risk Events (1h)", kpis["at_risk_events"], delta_color="inverse")
        st.metric("Late / At-Risk POs", kpis["late_pos"], delta_color="inverse")
        st.metric("OTIF Rate", f"{kpis['otif_pct']}%")
        st.divider()
        if st.button("⟳ Refresh"):
            st.cache_data.clear()
        auto = st.checkbox("Auto-refresh (30s)", value=False)
        if auto:
            time.sleep(30)
            st.rerun()


def render_utilization_heatmap(df_wc: pd.DataFrame) -> None:
    st.subheader("Work Center Utilization & Delay")
    if df_wc.empty:
        st.info("No work center data yet. Run `python simulate_erp.py` to generate data.")
        return

    fig = px.scatter(
        df_wc,
        x="avg_utilization",
        y="avg_delay",
        color="department",
        size="event_count",
        size_max=40,
        hover_name="name",
        hover_data={"wc_id": True, "type": True, "avg_delay": ":.1f", "avg_utilization": ":.2f"},
        labels={
            "avg_utilization": "Avg Utilization (0–1)",
            "avg_delay": "Avg Delay (min)",
        },
        title="Work Center Performance: Utilization vs Delay",
        color_discrete_sequence=px.colors.qualitative.Set2,
    )
    fig.add_vline(x=0.85, line_dash="dash", line_color="orange",
                  annotation_text="Target utilization 85%")
    fig.add_hline(y=30, line_dash="dash", line_color="red",
                  annotation_text="30-min delay threshold")
    fig.update_layout(height=450)
    st.plotly_chart(fig, use_container_width=True)


def render_wo_risk_scatter(df_wo: pd.DataFrame) -> None:
    st.subheader("Work Order Schedule Risk")
    if df_wo.empty:
        st.info("No work order data in the last hour.")
        return

    color_map = {"CRITICAL": "#d62728", "HIGH": "#ff7f0e", "MEDIUM": "#2ca02c", "LOW": "#1f77b4"}
    df_sorted = df_wo.sort_values("max_delay", ascending=False)

    fig = go.Figure()
    for priority in ["CRITICAL", "HIGH", "MEDIUM", "LOW"]:
        sub = df_sorted[df_sorted["priority"] == priority]
        if sub.empty:
            continue
        fig.add_trace(go.Bar(
            name=priority,
            x=sub["wo_id"],
            y=sub["max_delay"],
            marker_color=color_map[priority],
            hovertemplate=(
                "<b>%{x}</b><br>"
                "Max Delay: %{y:.1f} min<br>"
                "Product: %{customdata[0]}<br>"
                "Qty: %{customdata[1]}<br>"
                "Due: %{customdata[2]}<extra></extra>"
            ),
            customdata=sub[["product_id", "quantity", "due_date"]].values,
        ))

    fig.update_layout(
        title="Work Order Max Delay (last hour)",
        xaxis_title="Work Order ID",
        yaxis_title="Max Delay (minutes)",
        barmode="overlay",
        height=400,
    )
    fig.add_hline(y=60, line_dash="dash", line_color="red",
                  annotation_text="1-hour escalation threshold")
    st.plotly_chart(fig, use_container_width=True)


def render_procurement_risk_table(df_po: pd.DataFrame) -> None:
    st.subheader("Procurement Risk — Late & At-Risk Purchase Orders")
    if df_po.empty:
        st.info("No late or at-risk POs found.")
        return

    display_cols = [
        "po_id", "status", "delay_days", "supplier", "reliability",
        "material", "material_type", "promised_date", "affected_wo_count",
    ]
    df_display = df_po[display_cols].copy()
    df_display["delay_days"] = df_display["delay_days"].round(1)
    df_display["reliability"] = df_display["reliability"].round(3)
    df_display.columns = [
        "PO ID", "Status", "Delay (days)", "Supplier", "Reliability",
        "Material", "Type", "Promised Date", "Affected WOs",
    ]
    st.dataframe(df_display, use_container_width=True, height=350)


def render_cone_of_uncertainty(model, driver, wo_id: str) -> None:
    st.subheader(f"Delay Cone of Uncertainty — {wo_id}")

    events, remaining = query_work_order_routing(driver, wo_id)

    if not events and not remaining:
        st.warning("No routing data found for this work order.")
        return

    steps: list[dict[str, Any]] = []
    for e in events:
        steps.append({
            "step": e["wc_name"],
            "wc_id": e["wc_id"],
            "mean": e["delay"] or 0.0,
            "std": 0.0,
            "observed": True,
            "event_type": e.get("event_type", ""),
        })

    if remaining:
        remaining_ids = [r["wc_id"] for r in remaining]
        predictions = predict_downstream_delays(model, driver, remaining_ids)
        for r in remaining:
            mean_d, var_d = predictions.get(r["wc_id"], (0.0, 1.0))
            steps.append({
                "step": r["wc_name"],
                "wc_id": r["wc_id"],
                "mean": mean_d,
                "std": float(np.sqrt(max(var_d, 0.0))),
                "observed": False,
                "event_type": "PREDICTED",
            })

    if not steps:
        st.info("No routing steps available.")
        return

    df_steps = pd.DataFrame(steps)
    x_idx = list(range(len(df_steps)))
    x_labels = df_steps["step"].tolist()
    means = df_steps["mean"].tolist()
    stds = df_steps["std"].tolist()
    observed_mask = df_steps["observed"].tolist()

    fig = go.Figure()

    pred_x = [i for i, obs in enumerate(observed_mask) if not obs]
    pred_means = [means[i] for i in pred_x]
    pred_stds = [stds[i] for i in pred_x]

    if pred_x:
        scale = config.CONE_SCALE_FACTOR * 60
        upper = [m + s * scale for m, s in zip(pred_means, pred_stds)]
        lower = [m - s * scale for m, s in zip(pred_means, pred_stds)]

        fig.add_trace(go.Scatter(
            x=pred_x + pred_x[::-1],
            y=upper + lower[::-1],
            fill="toself",
            fillcolor="rgba(255, 165, 0, 0.25)",
            line=dict(color="rgba(255,165,0,0)"),
            name="Uncertainty cone",
            hoverinfo="skip",
        ))
        fig.add_trace(go.Scatter(
            x=pred_x,
            y=pred_means,
            mode="lines+markers",
            line=dict(color="orange", dash="dash", width=2),
            marker=dict(symbol="diamond", size=10),
            name="Predicted delay",
        ))

    obs_x = [i for i, obs in enumerate(observed_mask) if obs]
    obs_means = [means[i] for i in obs_x]
    fig.add_trace(go.Scatter(
        x=obs_x,
        y=obs_means,
        mode="lines+markers",
        line=dict(color="steelblue", width=2),
        marker=dict(size=10),
        name="Observed delay",
    ))

    fig.update_layout(
        xaxis=dict(tickvals=x_idx, ticktext=x_labels, tickangle=-30),
        yaxis_title="Delay (minutes)",
        title=f"Production Routing Delay — {wo_id}",
        height=400,
        legend=dict(orientation="h", y=1.02),
    )
    fig.add_hline(y=0, line_color="green", line_dash="dot", annotation_text="On schedule")
    fig.add_hline(y=60, line_color="red", line_dash="dash", annotation_text="1-hour threshold")

    st.plotly_chart(fig, use_container_width=True)

    st.caption("Routing step detail")
    df_display = df_steps[["step", "mean", "std", "observed", "event_type"]].copy()
    df_display.columns = ["Work Center", "Mean Delay (min)", "Std Dev", "Observed", "Event Type"]
    df_display["Mean Delay (min)"] = df_display["Mean Delay (min)"].round(1)
    df_display["Std Dev"] = df_display["Std Dev"].round(1)
    st.dataframe(df_display, use_container_width=True, hide_index=True)


# =============================================================================
# Main app
# =============================================================================
def main() -> None:
    driver = get_driver()
    model = load_model()

    try:
        kpis = query_kpis(driver)
    except Exception:
        kpis = {"active_wos": 0, "at_risk_events": 0, "late_pos": 0, "otif_pct": 0.0}
    render_kpi_sidebar(kpis)

    st.title("ProcureIQ — Production & Procurement Risk Intelligence")
    if model is None:
        st.warning(
            "No trained model found at `checkpoints/best_model.pt`. "
            "Predictions use historical averages. Run `python model_gnn.py` to train."
        )

    col1, col2 = st.columns([1, 1])
    with col1:
        try:
            df_wc = query_work_center_summary(driver)
        except Exception as exc:
            df_wc = pd.DataFrame()
            st.error(f"Work center query failed: {exc}")
        render_utilization_heatmap(df_wc)

    with col2:
        try:
            df_wo = query_work_orders_at_risk(driver)
        except Exception as exc:
            df_wo = pd.DataFrame()
            st.error(f"Work order query failed: {exc}")
        render_wo_risk_scatter(df_wo)

    try:
        df_po = query_procurement_risks(driver)
    except Exception as exc:
        df_po = pd.DataFrame()
        st.error(f"Procurement query failed: {exc}")
    render_procurement_risk_table(df_po)

    st.divider()
    wo_options = df_wo["wo_id"].tolist() if not df_wo.empty else []
    if wo_options:
        selected_wo = st.selectbox(
            "Select a Work Order to see its delay Cone of Uncertainty:",
            options=wo_options,
            index=0,
        )
        if selected_wo:
            render_cone_of_uncertainty(model, driver, selected_wo)
    else:
        st.info("No active work orders to display. Run `python simulate_erp.py` to generate data.")


if __name__ == "__main__":
    main()
