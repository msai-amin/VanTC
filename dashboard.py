#!/usr/bin/env python3
"""
VanTC -- Cone of Uncertainty Dashboard
=======================================
Streamlit + PyDeck application that visualises live Vancouver transit
positions and renders a **Cone of Uncertainty** for predicted delays
when a user selects a bus.

Layers
------
1. ScatterplotLayer  -- live bus positions (green dots).
2. PathLayer         -- predicted route centre-line for the selected bus.
3. PolygonLayer      -- "Cone of Uncertainty" whose width at each
                        downstream stop is proportional to sqrt(variance)
                        from the A3T-GCN model.
4. TextLayer         -- predicted arrival times at downstream stops.

Usage:
    streamlit run dashboard.py
"""

from __future__ import annotations

import math
import time
from typing import Any

import numpy as np
import pandas as pd
import pydeck as pdk
import streamlit as st
import torch
from neo4j import GraphDatabase

import config
from model_gnn import CausalDelayPredictor

# =============================================================================
# Page configuration
# =============================================================================
st.set_page_config(
    page_title="VanTC -- Transit Digital Twin",
    page_icon="🚌",
    layout="wide",
    initial_sidebar_state="expanded",
)

# =============================================================================
# Neo4j connection (cached for the session)
# =============================================================================

@st.cache_resource
def get_neo4j_driver():
    return GraphDatabase.driver(
        config.NEO4J_URI,
        auth=(config.NEO4J_USER, config.NEO4J_PASSWORD),
    )


# =============================================================================
# Model loading (cached)
# =============================================================================

@st.cache_resource
def load_model() -> CausalDelayPredictor | None:
    """Load the trained A3T-GCN checkpoint (CPU inference)."""
    if not config.CHECKPOINT_PATH.exists():
        return None

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(config.CHECKPOINT_PATH, map_location=device, weights_only=False)
    model_cfg = checkpoint["config"]
    model = CausalDelayPredictor(
        in_channels=model_cfg["in_channels"],
        hidden_dim=model_cfg["hidden_dim"],
        periods=model_cfg["periods"],
        horizon=model_cfg["horizon"],
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model


# =============================================================================
# Data queries
# =============================================================================

def fetch_live_positions(driver) -> pd.DataFrame:
    """Get the latest observation per vehicle from Neo4j."""
    with driver.session() as session:
        result = session.run(
            """
            MATCH (v:Vehicle)-[:OBSERVED]->(obs:Observation)
            WITH v, obs ORDER BY obs.timestamp DESC
            WITH v, collect(obs)[0] AS latest
            RETURN
                v.vehicle_id   AS vehicle_id,
                v.label        AS label,
                latest.lat     AS lat,
                latest.lon     AS lon,
                latest.speed   AS speed,
                latest.delay_s AS delay_s,
                latest.trip_id AS trip_id,
                latest.route_id AS route_id,
                latest.stop_id  AS stop_id,
                latest.timestamp AS timestamp
            """
        )
        rows = [dict(r) for r in result]
    if not rows:
        return pd.DataFrame(columns=[
            "vehicle_id", "label", "lat", "lon", "speed",
            "delay_s", "trip_id", "route_id", "stop_id", "timestamp",
        ])
    return pd.DataFrame(rows)


def fetch_downstream_stops(driver, route_id: str, current_stop_id: str) -> list[dict[str, Any]]:
    """
    Fetch the ordered list of stops AFTER ``current_stop_id`` along the route.
    Returns list of dicts with keys: stop_id, name, lat, lon, stop_sequence.
    """
    with driver.session() as session:
        # First, find the sequence number of the current stop on this route.
        result = session.run(
            """
            MATCH (r:Route {route_id: $route_id})-[srv:SERVES]->(s:Stop {stop_id: $stop_id})
            RETURN srv.stop_sequence AS seq
            LIMIT 1
            """,
            {"route_id": route_id, "stop_id": current_stop_id},
        )
        record = result.single()
        if record is None:
            return []
        current_seq = record["seq"] or 0

        # Fetch all downstream stops (higher sequence).
        result = session.run(
            """
            MATCH (r:Route {route_id: $route_id})-[srv:SERVES]->(s:Stop)
            WHERE srv.stop_sequence > $seq
            RETURN s.stop_id AS stop_id,
                   s.name    AS name,
                   s.lat     AS lat,
                   s.lon     AS lon,
                   srv.stop_sequence AS stop_sequence
            ORDER BY srv.stop_sequence
            """,
            {"route_id": route_id, "seq": current_seq},
        )
        return [dict(r) for r in result]


def fetch_delay_window_for_stops(
    driver,
    sid_to_idx: dict[str, int],
    num_nodes: int,
) -> np.ndarray | None:
    """
    Fetch the latest 30-minute delay window for all stops.

    Returns
    -------
    ndarray [num_nodes, in_channels, periods] or None
    """
    with driver.session() as session:
        result = session.run(
            """
            MATCH (obs:Observation)
            WHERE obs.delay_s IS NOT NULL AND obs.stop_id IS NOT NULL
            WITH obs ORDER BY obs.timestamp DESC LIMIT 50000
            RETURN obs.stop_id AS sid, obs.timestamp AS ts, obs.delay_s AS delay
            ORDER BY obs.timestamp
            """
        )
        records = [(r["sid"], r["ts"], r["delay"]) for r in result]

    if not records:
        return None

    min_ts = min(r[1] for r in records)
    max_ts = max(r[1] for r in records)
    num_minutes = (max_ts - min_ts) // 60 + 1

    if num_minutes < config.PERIODS:
        return None

    delay_grid = np.full((num_minutes, num_nodes), 0.0, dtype=np.float32)
    for sid, ts, delay in records:
        idx = sid_to_idx.get(sid)
        if idx is not None:
            minute_idx = (ts - min_ts) // 60
            if 0 <= minute_idx < num_minutes:
                delay_grid[minute_idx, idx] = delay

    # Take the last `periods` minutes.
    window = delay_grid[-config.PERIODS :, :]  # [30, N]

    # Build feature tensor: [N, C, P]
    # FastRP placeholder (zeros -- real embeddings would come from Neo4j)
    fastrp = np.zeros((num_nodes, config.FASTRP_DIM), dtype=np.float32)
    # Try to load actual FastRP embeddings.
    try:
        with driver.session() as session:
            result = session.run(
                "MATCH (s:Stop) WHERE s.fastrp IS NOT NULL "
                "RETURN s.stop_id AS sid, s.fastrp AS emb"
            )
            for r in result:
                idx = sid_to_idx.get(r["sid"])
                if idx is not None and r["emb"] is not None:
                    fastrp[idx, :] = np.array(r["emb"][: config.FASTRP_DIM], dtype=np.float32)
    except Exception:
        pass

    # fastrp: [N, 64] -> [N, 64, 30]  (broadcast across time)
    fastrp_exp = np.broadcast_to(
        fastrp[:, :, np.newaxis], (num_nodes, config.FASTRP_DIM, config.PERIODS)
    ).copy()

    # delay: [30, N] -> [N, 1, 30]
    delay_exp = window.T[:, np.newaxis, :]  # [N, 1, 30]

    x = np.concatenate([fastrp_exp, delay_exp], axis=1).astype(np.float32)  # [N, 65, 30]
    return x


def fetch_stop_index(driver) -> tuple[dict[str, int], int]:
    """Return (stop_id -> index mapping, num_nodes)."""
    with driver.session() as session:
        result = session.run("MATCH (s:Stop) RETURN s.stop_id AS sid ORDER BY s.stop_id")
        stop_ids = [r["sid"] for r in result]
    return {sid: i for i, sid in enumerate(stop_ids)}, len(stop_ids)


def fetch_edge_index(driver, sid_to_idx: dict[str, int]) -> np.ndarray:
    """Return edge_index [2, E] as numpy array."""
    with driver.session() as session:
        result = session.run(
            "MATCH (s1:Stop)-[:CONNECTED_TO]->(s2:Stop) "
            "RETURN s1.stop_id AS src, s2.stop_id AS dst"
        )
        edges = [
            (sid_to_idx[r["src"]], sid_to_idx[r["dst"]])
            for r in result
            if r["src"] in sid_to_idx and r["dst"] in sid_to_idx
        ]
    if not edges:
        return np.zeros((2, 0), dtype=np.int64)
    src, dst = zip(*edges)
    return np.array([src, dst], dtype=np.int64)


# =============================================================================
# Cone of Uncertainty geometry
# =============================================================================

def _perpendicular_offset(
    lat1: float, lon1: float,
    lat2: float, lon2: float,
    offset_deg: float,
) -> tuple[tuple[float, float], tuple[float, float]]:
    """
    Given a path segment (lat1,lon1)->(lat2,lon2), compute left and right
    offset points at the midpoint, perpendicular to the path direction.
    ``offset_deg`` is the lateral displacement in approximate degrees.
    """
    mid_lat = (lat1 + lat2) / 2
    mid_lon = (lon1 + lon2) / 2
    dx = lon2 - lon1
    dy = lat2 - lat1
    length = math.hypot(dx, dy) or 1e-9
    # Unit perpendicular (rotated 90 degrees)
    perp_dx = -dy / length
    perp_dy = dx / length
    left = (mid_lon + perp_dx * offset_deg, mid_lat + perp_dy * offset_deg)
    right = (mid_lon - perp_dx * offset_deg, mid_lat - perp_dy * offset_deg)
    return left, right


def build_cone_polygon(
    stops: list[dict[str, Any]],
    variances: list[float],
    scale: float = config.CONE_SCALE_FACTOR,
) -> list[list[float]] | None:
    """
    Build a closed polygon representing the Cone of Uncertainty.

    Parameters
    ----------
    stops : list of dicts with lat, lon keys.
    variances : variance value for each stop (same length as stops).
    scale : multiplier converting variance to lateral offset in degrees.

    Returns
    -------
    List of [lon, lat] pairs forming a closed polygon, or None if < 2 stops.
    """
    if len(stops) < 2:
        return None

    left_points: list[tuple[float, float]] = []
    right_points: list[tuple[float, float]] = []

    for i in range(len(stops) - 1):
        s1, s2 = stops[i], stops[i + 1]
        if s1.get("lat") is None or s2.get("lat") is None:
            continue

        # Average variance of the two endpoints.
        avg_var = (variances[i] + variances[i + 1]) / 2
        offset = scale * math.sqrt(max(avg_var, 0))

        left, right = _perpendicular_offset(
            s1["lat"], s1["lon"], s2["lat"], s2["lon"], offset
        )
        left_points.append(left)
        right_points.append(right)

    if not left_points:
        return None

    # Close the polygon: left forward, then right reversed.
    polygon = [list(p) for p in left_points] + [list(p) for p in reversed(right_points)]
    polygon.append(polygon[0])  # close the ring
    return polygon


# =============================================================================
# Colour helpers
# =============================================================================

def variance_to_rgba(var_val: float, max_var: float) -> list[int]:
    """Map variance to a green->yellow->red colour ramp with alpha."""
    t = min(var_val / max(max_var, 1e-6), 1.0)
    r = int(255 * min(2 * t, 1.0))
    g = int(255 * min(2 * (1 - t), 1.0))
    return [r, g, 0, config.CONE_OPACITY]


def delay_to_colour(delay_s: float | None) -> list[int]:
    """Colour a bus dot by its current delay."""
    if delay_s is None:
        return [100, 100, 100, 200]  # grey = unknown
    if delay_s <= 0:
        return [0, 200, 0, 220]      # green = on time / early
    if delay_s <= 300:
        return [255, 200, 0, 220]     # yellow = < 5 min late
    return [255, 50, 50, 220]          # red = > 5 min late


# =============================================================================
# Dashboard
# =============================================================================

def main() -> None:
    st.title("VanTC -- Vancouver Transit Digital Twin")
    st.markdown(
        "Real-time transit positions with **Cone of Uncertainty** delay predictions "
        "powered by a Spatio-Temporal GNN (A3T-GCN) on NVIDIA DGX Spark."
    )

    driver = get_neo4j_driver()
    model = load_model()

    # Sidebar controls.
    with st.sidebar:
        st.header("Controls")
        auto_refresh = st.toggle("Auto-refresh (30s)", value=True)
        if st.button("Refresh now"):
            st.cache_data.clear()

        if model is None:
            st.warning(
                "No trained model found.  "
                "Run `python model_gnn.py` to train the A3T-GCN first.  "
                "The map will still show live bus positions."
            )

    # ---- Fetch live data ----
    positions_df = fetch_live_positions(driver)

    if positions_df.empty:
        st.info(
            "No vehicle positions in the database yet.  "
            "Start the ingestion pipeline: `python ingest_translink.py`"
        )
        return

    # Assign dot colours.
    positions_df["color"] = positions_df["delay_s"].apply(delay_to_colour)

    # ---- Vehicle selector ----
    vehicle_ids = sorted(positions_df["vehicle_id"].dropna().unique().tolist())
    selected_vehicle = st.sidebar.selectbox(
        "Select a bus for prediction",
        options=["(none)"] + vehicle_ids,
    )

    # ---- Build map layers ----
    layers: list[pdk.Layer] = []

    # Layer 1: Live bus positions.
    layers.append(
        pdk.Layer(
            "ScatterplotLayer",
            data=positions_df,
            get_position=["lon", "lat"],
            get_color="color",
            get_radius=60,
            pickable=True,
            auto_highlight=True,
        )
    )

    tooltip_text = (
        "<b>Bus {vehicle_id}</b> ({label})<br/>"
        "Route: {route_id}<br/>"
        "Delay: {delay_s}s<br/>"
        "Speed: {speed} m/s"
    )

    # ---- Prediction for selected vehicle ----
    prediction_info: str = ""

    if selected_vehicle != "(none)" and model is not None:
        row = positions_df[positions_df["vehicle_id"] == selected_vehicle].iloc[0]
        route_id = row.get("route_id")
        stop_id = row.get("stop_id")

        if route_id and stop_id:
            downstream = fetch_downstream_stops(driver, route_id, stop_id)

            if downstream:
                # Limit to PREDICTION_STEPS downstream stops.
                downstream = downstream[: config.PREDICTION_STEPS]

                # Run model inference.
                sid_to_idx, num_nodes = fetch_stop_index(driver)
                x_input = fetch_delay_window_for_stops(driver, sid_to_idx, num_nodes)

                if x_input is not None:
                    edge_index_np = fetch_edge_index(driver, sid_to_idx)
                    device = next(model.parameters()).device

                    x_t = torch.from_numpy(x_input).float().to(device)
                    ei_t = torch.from_numpy(edge_index_np).long().to(device)

                    with torch.no_grad():
                        mean, log_var, _ = model(x_t, ei_t)
                    mean_np = mean.cpu().numpy().flatten()
                    var_np = np.exp(log_var.cpu().numpy().flatten())

                    # Extract predictions for downstream stops.
                    stop_means: list[float] = []
                    stop_vars: list[float] = []
                    for ds in downstream:
                        idx = sid_to_idx.get(ds["stop_id"])
                        if idx is not None:
                            stop_means.append(float(mean_np[idx]))
                            stop_vars.append(float(var_np[idx]))
                        else:
                            stop_means.append(0.0)
                            stop_vars.append(1.0)

                    # Build cone polygon.
                    cone_polygon = build_cone_polygon(downstream, stop_vars)
                    max_var = max(stop_vars) if stop_vars else 1.0

                    if cone_polygon:
                        cone_color = variance_to_rgba(np.mean(stop_vars), max_var)
                        layers.append(
                            pdk.Layer(
                                "PolygonLayer",
                                data=[{"polygon": cone_polygon, "color": cone_color}],
                                get_polygon="polygon",
                                get_fill_color="color",
                                get_line_color=[255, 255, 255, 100],
                                get_line_width=2,
                                filled=True,
                                stroked=True,
                                pickable=False,
                                opacity=0.5,
                            )
                        )

                    # Path centre-line.
                    path_coords = [
                        [ds["lon"], ds["lat"]]
                        for ds in downstream
                        if ds.get("lat") is not None
                    ]
                    if len(path_coords) >= 2:
                        layers.append(
                            pdk.Layer(
                                "PathLayer",
                                data=[{"path": path_coords, "color": [0, 150, 255]}],
                                get_path="path",
                                get_color="color",
                                get_width=4,
                                width_min_pixels=2,
                            )
                        )

                    # Text labels at stops.
                    text_data = []
                    for i, ds in enumerate(downstream):
                        if ds.get("lat") is None:
                            continue
                        pred_delay = stop_means[i]
                        text_data.append({
                            "position": [ds["lon"], ds["lat"]],
                            "text": f"{pred_delay:+.0f}s",
                        })
                    if text_data:
                        layers.append(
                            pdk.Layer(
                                "TextLayer",
                                data=text_data,
                                get_position="position",
                                get_text="text",
                                get_size=14,
                                get_color=[255, 255, 255, 230],
                                get_angle=0,
                                background=True,
                                get_background_color=[0, 0, 0, 160],
                                font_family="monospace",
                            )
                        )

                    prediction_info = (
                        f"Predictions for **Bus {selected_vehicle}** "
                        f"(Route {route_id}) -- next {len(downstream)} stops.  \n"
                        f"Mean predicted delay: **{np.mean(stop_means):+.1f}s**  |  "
                        f"Avg uncertainty (std): **{np.mean(np.sqrt(stop_vars)):.1f}s**"
                    )
                else:
                    prediction_info = "Insufficient delay history for prediction."
            else:
                prediction_info = "No downstream stops found for this route."
        else:
            prediction_info = "Selected bus has no route/stop information."

    # ---- Render map ----
    view_state = pdk.ViewState(
        latitude=config.MAP_CENTER_LAT,
        longitude=config.MAP_CENTER_LON,
        zoom=config.MAP_DEFAULT_ZOOM,
        pitch=30,
    )

    deck = pdk.Deck(
        layers=layers,
        initial_view_state=view_state,
        map_style="mapbox://styles/mapbox/dark-v11",
        tooltip={"html": tooltip_text, "style": {"color": "white"}},
    )

    st.pydeck_chart(deck, use_container_width=True)

    if prediction_info:
        st.markdown(prediction_info)

    # ---- Stats sidebar ----
    with st.sidebar:
        st.divider()
        st.metric("Active buses", len(positions_df))
        delayed = positions_df[positions_df["delay_s"].notna() & (positions_df["delay_s"] > 0)]
        st.metric("Delayed buses", len(delayed))
        if not delayed.empty:
            st.metric("Avg delay", f"{delayed['delay_s'].mean():.0f}s")
            st.metric("Max delay", f"{delayed['delay_s'].max():.0f}s")

    # ---- Auto-refresh ----
    if auto_refresh:
        time.sleep(30)
        st.rerun()


if __name__ == "__main__":
    main()
