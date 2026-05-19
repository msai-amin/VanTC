#!/usr/bin/env python3
"""
ProcureIQ -- Production Schedule Risk Predictor (A3T-GCN with Uncertainty)
===========================================================================
Spatio-Temporal Graph Neural Network that predicts production delay propagation
30 minutes into the future, trained **full-batch** on the DGX Spark's 128 GB
unified memory (no neighbour sampling required).

The model takes two input signals per work center per timestep:
  1. Production delay (minutes) — from WorkOrderEvent observations
  2. Procurement delay (days, averaged from open POs for consumed materials) —
     captures the causal upstream pressure from the supply chain

Architecture
------------
  Input  -> A3T-GCN (Attention Temporal GCN)  ->  dual-head FC
  [num_nodes, in_channels, periods]               mean    [num_nodes, horizon]
                                                  log_var [num_nodes, horizon]

  in_channels = 64 (FastRP) + 1 (prod delay) + 1 (procurement delay) = 66

Loss: GaussianNLLLoss (jointly optimises mean and variance).

Data pipeline
-------------
1. Read static graph topology (WorkCenter-[:ROUTES_TO]->WorkCenter) from Neo4j.
2. Run FastRP on the work-center graph; read embeddings from WorkCenter nodes.
3. Read sliding-window production delay tensors from WorkOrderEvent chain.
4. Read sliding-window procurement delay tensors from PurchaseOrder history.
5. Assemble a full-batch Data object and move it to the Blackwell GPU.
6. Train for config.NUM_EPOCHS epochs; checkpoint the best model.

Usage:
    python model_gnn.py                # train from scratch
    python model_gnn.py --evaluate     # evaluate best checkpoint
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

try:
    from torch_geometric_temporal.nn.recurrent import A3TGCN
except ImportError:
    print(
        "ERROR: torch-geometric-temporal is not installed.\n"
        "  pip install torch-geometric-temporal\n"
        "Or build the training Docker image:  docker build -f Dockerfile.train -t procureiq-train ."
    )
    sys.exit(1)

from neo4j import GraphDatabase

import config

# =============================================================================
# Logging
# =============================================================================
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger("procureiq.model")

# =============================================================================
# Device selection (Grace Blackwell unified memory)
# =============================================================================
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
log.info("Using device: %s", DEVICE)
if DEVICE.type == "cuda":
    _props = torch.cuda.get_device_properties(0)
    _mem = getattr(_props, "total_memory", None) or getattr(_props, "total_mem", 0)
    log.info(
        "GPU: %s  |  CUDA %s  |  Memory: %.1f GB",
        torch.cuda.get_device_name(0),
        torch.version.cuda,
        _mem / 1e9,
    )


# =============================================================================
# Model Definition
# =============================================================================
class ProductionRiskPredictor(nn.Module):
    """
    A3T-GCN with dual-head output for probabilistic production delay prediction.

    Predicts the expected delay (minutes) at each work center at T+30min,
    along with a variance estimate that quantifies schedule risk.

    Parameters
    ----------
    in_channels : int
        Input features per work center per timestep (default 66:
        64 FastRP + 1 production delay + 1 procurement delay).
    hidden_dim : int
        Hidden dimension of the A3T-GCN recurrent layer.
    periods : int
        Historical timesteps in the sliding window.
    horizon : int
        Prediction steps ahead (default 1 = T+30 min).
    """

    def __init__(
        self,
        in_channels: int = config.IN_CHANNELS,
        hidden_dim: int = config.HIDDEN_DIM,
        periods: int = config.PERIODS,
        horizon: int = config.HORIZON,
    ):
        super().__init__()
        self.a3tgcn = A3TGCN(
            in_channels=in_channels,
            out_channels=hidden_dim,
            periods=periods,
        )
        self.head_mean = nn.Linear(hidden_dim, horizon)
        self.head_logvar = nn.Linear(hidden_dim, horizon)

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_weight: torch.Tensor | None = None,
        h: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Parameters
        ----------
        x : Tensor [num_nodes, in_channels, periods]
        edge_index : Tensor [2, num_edges]
        edge_weight : Tensor [num_edges] or None
        h : Tensor [num_nodes, hidden_dim] or None

        Returns
        -------
        mean : Tensor [num_nodes, horizon]   -- predicted delay in minutes
        log_var : Tensor [num_nodes, horizon] -- log-variance (schedule risk)
        h_new : Tensor [num_nodes, hidden_dim]
        """
        h_new = self.a3tgcn(x, edge_index, edge_weight, h)
        mean = self.head_mean(h_new)
        log_var = self.head_logvar(h_new)
        return mean, log_var, h_new


# =============================================================================
# Neo4j Data Extraction
# =============================================================================
class Neo4jDataExtractor:
    """
    Reads the manufacturing graph from Neo4j and assembles PyTorch tensors.

    1. Static topology: WorkCenter-[:ROUTES_TO]->WorkCenter edge index.
    2. FastRP embeddings: pre-computed via Neo4j GDS on the routing graph.
    3. Production delay windows: sliding-window delay values from WorkOrderEvents.
    4. Procurement delay windows: avg PO delay per work center per minute bucket.
    """

    def __init__(self, uri: str, user: str, password: str):
        self.driver = GraphDatabase.driver(uri, auth=(user, password))

    def close(self) -> None:
        self.driver.close()

    # ----- Static graph topology -------------------------------------------
    def get_edge_index(self) -> tuple[np.ndarray, dict[str, int]]:
        """
        Return (edge_index [2, E], work_center_id_to_idx mapping).
        """
        with self.driver.session() as session:
            result = session.run(
                "MATCH (wc:WorkCenter) RETURN wc.id AS wc_id ORDER BY wc.id"
            )
            wc_ids = [r["wc_id"] for r in result]

        wc_to_idx = {wc_id: i for i, wc_id in enumerate(wc_ids)}

        with self.driver.session() as session:
            result = session.run(
                """
                MATCH (a:WorkCenter)-[:ROUTES_TO]->(b:WorkCenter)
                RETURN a.id AS src, b.id AS dst
                """
            )
            edges = [
                (wc_to_idx[r["src"]], wc_to_idx[r["dst"]])
                for r in result
                if r["src"] in wc_to_idx and r["dst"] in wc_to_idx
            ]

        if not edges:
            log.warning("No ROUTES_TO edges found; returning empty edge index")
            return np.zeros((2, 0), dtype=np.int64), wc_to_idx

        src, dst = zip(*edges)
        edge_index = np.array([src, dst], dtype=np.int64)
        log.info(
            "Graph topology: %d work centers, %d routing edges",
            len(wc_ids), len(edges),
        )
        return edge_index, wc_to_idx

    # ----- FastRP embeddings -----------------------------------------------
    def compute_fastrp_embeddings(self, dim: int = config.FASTRP_DIM) -> None:
        """
        Project the work-center routing graph into GDS and run FastRP,
        writing embeddings back to WorkCenter nodes as a 'fastrp' property.
        """
        with self.driver.session() as session:
            session.run(
                "CALL gds.graph.drop('work_center_graph', false) YIELD graphName RETURN graphName"
            )
            session.run(
                """
                CALL gds.graph.project(
                    'work_center_graph',
                    'WorkCenter',
                    'ROUTES_TO'
                )
                """
            )
            session.run(
                """
                CALL gds.fastRP.write(
                    'work_center_graph',
                    {
                        embeddingDimension: $dim,
                        iterationWeights: [0.8, 1.0, 1.0, 1.0],
                        randomSeed: 42,
                        writeProperty: 'fastrp'
                    }
                )
                """,
                {"dim": dim},
            )
        log.info("FastRP embeddings (dim=%d) written to :WorkCenter nodes", dim)

    def get_fastrp_embeddings(self, wc_to_idx: dict[str, int]) -> np.ndarray:
        """
        Read FastRP embeddings from WorkCenter nodes.

        Returns
        -------
        embeddings : ndarray [num_nodes, fastrp_dim]
        """
        num_nodes = len(wc_to_idx)
        dim = config.FASTRP_DIM
        embeddings = np.zeros((num_nodes, dim), dtype=np.float32)

        with self.driver.session() as session:
            result = session.run(
                "MATCH (wc:WorkCenter) WHERE wc.fastrp IS NOT NULL "
                "RETURN wc.id AS wc_id, wc.fastrp AS emb"
            )
            for r in result:
                idx = wc_to_idx.get(r["wc_id"])
                if idx is not None and r["emb"] is not None:
                    embeddings[idx, :] = np.array(r["emb"][:dim], dtype=np.float32)

        log.info(
            "Loaded FastRP embeddings for %d / %d work centers",
            np.count_nonzero(embeddings.sum(1)), num_nodes,
        )
        return embeddings

    # ----- Production delay windows ----------------------------------------
    def get_delay_windows(
        self,
        wc_to_idx: dict[str, int],
        window_minutes: int = config.PERIODS,
        horizon_minutes: int = 30,
    ) -> tuple[np.ndarray, np.ndarray, list[int]]:
        """
        Extract sliding-window production delay features from WorkOrderEvents.

        For each minute T in the observation timeline:
          - Feature: delay_minutes at [T-window ... T-1] for every work center.
          - Target:  delay_minutes at T+horizon for every work center.

        Returns
        -------
        x_delays : ndarray [num_snapshots, num_nodes, window_minutes]
        y_delays : ndarray [num_snapshots, num_nodes]
        timestamps : list[int]
        """
        num_nodes = len(wc_to_idx)

        with self.driver.session() as session:
            result = session.run(
                """
                MATCH (evt:WorkOrderEvent)
                WHERE evt.delay_minutes IS NOT NULL
                  AND evt.work_center_id IS NOT NULL
                RETURN evt.work_center_id AS wc_id,
                       evt.timestamp      AS ts,
                       evt.delay_minutes  AS delay
                ORDER BY evt.timestamp
                """
            )
            records = [(r["wc_id"], r["ts"], r["delay"]) for r in result]

        if not records:
            log.warning("No WorkOrderEvents found; returning empty tensors")
            return (
                np.zeros((0, num_nodes, window_minutes), dtype=np.float32),
                np.zeros((0, num_nodes), dtype=np.float32),
                [],
            )

        min_ts = min(r[1] for r in records)
        max_ts = max(r[1] for r in records)
        num_minutes = (max_ts - min_ts) // 60 + 1

        delay_grid = np.full((num_minutes, num_nodes), np.nan, dtype=np.float32)
        for wc_id, ts, delay in records:
            idx = wc_to_idx.get(wc_id)
            if idx is not None:
                minute_idx = (ts - min_ts) // 60
                if 0 <= minute_idx < num_minutes:
                    delay_grid[minute_idx, idx] = delay

        # Forward-fill NaN (last observed delay carried forward)
        for col in range(num_nodes):
            last_valid = np.nan
            for row in range(num_minutes):
                if np.isnan(delay_grid[row, col]):
                    delay_grid[row, col] = last_valid
                else:
                    last_valid = delay_grid[row, col]

        x_list: list[np.ndarray] = []
        y_list: list[np.ndarray] = []
        ts_list: list[int] = []

        for t in range(window_minutes, num_minutes - horizon_minutes):
            x_list.append(delay_grid[t - window_minutes : t, :].T)  # [N, window]
            y_list.append(delay_grid[t + horizon_minutes, :])        # [N]
            ts_list.append(min_ts + t * 60)

        if not x_list:
            return (
                np.zeros((0, num_nodes, window_minutes), dtype=np.float32),
                np.zeros((0, num_nodes), dtype=np.float32),
                [],
            )

        x_delays = np.stack(x_list, axis=0)   # [S, N, window]
        y_delays = np.stack(y_list, axis=0)    # [S, N]

        log.info(
            "Production delay: %d snapshots  (nodes=%d, window=%d, horizon=%d)",
            len(x_list), num_nodes, window_minutes, horizon_minutes,
        )
        return x_delays, y_delays, ts_list

    # ----- Procurement delay windows ---------------------------------------
    def get_procurement_delay_windows(
        self,
        wc_to_idx: dict[str, int],
        timestamps: list[int],
        window_minutes: int = config.PERIODS,
    ) -> np.ndarray:
        """
        For each work center and each training snapshot, compute the average
        PO delivery delay (days) of materials consumed by that work center.

        This feature captures upstream supply-chain pressure propagating into
        production scheduling risk.

        Returns
        -------
        x_procurement : ndarray [num_snapshots, num_nodes, window_minutes]
            Average open PO delay per work center per time step.
        """
        num_nodes = len(wc_to_idx)
        num_snapshots = len(timestamps)

        if num_snapshots == 0:
            return np.zeros((0, num_nodes, window_minutes), dtype=np.float32)

        with self.driver.session() as session:
            result = session.run(
                """
                MATCH (po:PurchaseOrder)-[:PROCURES]->(m:Material)
                      <-[:CONSUMES]-(:WorkOrder)
                      -[:HAS_EVENT]->(evt:WorkOrderEvent)
                      -[:AT_WORK_CENTER]->(wc:WorkCenter)
                WHERE po.delay_days IS NOT NULL
                RETURN wc.id AS wc_id,
                       evt.timestamp AS ts,
                       po.delay_days AS po_delay
                ORDER BY evt.timestamp
                """
            )
            po_records = [(r["wc_id"], r["ts"], r["po_delay"]) for r in result]

        if not po_records:
            log.warning("No procurement delay data found; using zeros for procurement feature")
            return np.zeros((num_snapshots, num_nodes, window_minutes), dtype=np.float32)

        min_ts = min(r[1] for r in po_records)
        max_ts = max(r[1] for r in po_records)
        num_minutes = max(1, (max_ts - min_ts) // 60 + 1)

        po_grid = np.full((num_minutes, num_nodes), np.nan, dtype=np.float32)
        counts = np.zeros((num_minutes, num_nodes), dtype=np.float32)

        for wc_id, ts, po_delay in po_records:
            idx = wc_to_idx.get(wc_id)
            if idx is not None:
                minute_idx = (ts - min_ts) // 60
                if 0 <= minute_idx < num_minutes:
                    if np.isnan(po_grid[minute_idx, idx]):
                        po_grid[minute_idx, idx] = po_delay
                    else:
                        po_grid[minute_idx, idx] += po_delay
                    counts[minute_idx, idx] += 1

        # Average where we have multiple records
        mask = counts > 0
        po_grid[mask] = po_grid[mask] / counts[mask]

        # Forward-fill
        for col in range(num_nodes):
            last_valid = 0.0
            for row in range(num_minutes):
                if np.isnan(po_grid[row, col]):
                    po_grid[row, col] = last_valid
                else:
                    last_valid = po_grid[row, col]

        # Build windows aligned to the production delay timestamps
        x_list: list[np.ndarray] = []
        for ref_ts in timestamps:
            t = (ref_ts - min_ts) // 60
            t = max(window_minutes, min(t, num_minutes - 1))
            window = po_grid[max(0, t - window_minutes) : t, :]
            if window.shape[0] < window_minutes:
                # Pad with zeros at the beginning if not enough history
                pad = np.zeros((window_minutes - window.shape[0], num_nodes), dtype=np.float32)
                window = np.vstack([pad, window])
            x_list.append(window.T)  # [N, window]

        x_procurement = np.stack(x_list, axis=0)  # [S, N, window]
        log.info(
            "Procurement delay: %d snapshots  (nodes=%d, window=%d)",
            num_snapshots, num_nodes, window_minutes,
        )
        return x_procurement


# =============================================================================
# Dataset assembly
# =============================================================================
def build_dataset(extractor: Neo4jDataExtractor) -> dict[str, Any]:
    """
    Pull all data from Neo4j and assemble tensors for training.

    Feature vector per node per timestep (66 dims):
      [fastrp_0 .. fastrp_63, prod_delay, procurement_delay]

    Tensors are stored separately and combined per-snapshot on-the-fly during
    training to avoid a ~100 GB [S, N, 66, 30] pre-allocation.

    Returns a dict with keys:
        edge_index, fastrp, x_delays, x_procurement, y_all,
        num_nodes, num_snapshots, wc_to_idx
    """
    edge_index_np, wc_to_idx = extractor.get_edge_index()
    num_nodes = len(wc_to_idx)

    extractor.compute_fastrp_embeddings(dim=config.FASTRP_DIM)
    fastrp = extractor.get_fastrp_embeddings(wc_to_idx)  # [N, 64]

    x_delays, y_delays, timestamps = extractor.get_delay_windows(wc_to_idx)
    # x_delays: [S, N, 30]   y_delays: [S, N]

    if x_delays.shape[0] == 0:
        log.error("No training data.  Run the simulation first:  python simulate_erp.py")
        sys.exit(1)

    x_procurement = extractor.get_procurement_delay_windows(wc_to_idx, timestamps)
    # x_procurement: [S, N, 30]

    num_snapshots = x_delays.shape[0]

    np.nan_to_num(x_delays, copy=False, nan=0.0)
    np.nan_to_num(x_procurement, copy=False, nan=0.0)
    np.nan_to_num(y_delays, copy=False, nan=0.0)
    np.nan_to_num(fastrp, copy=False, nan=0.0)

    # fastrp_t: [N, 64, 1] — broadcast-ready for per-snapshot concat
    fastrp_t = torch.from_numpy(fastrp).float().unsqueeze(-1)

    log.info(
        "Dataset ready: %d snapshots, %d work centers, %d feature channels, %d periods",
        num_snapshots, num_nodes, config.IN_CHANNELS, config.PERIODS,
    )

    return {
        "edge_index":     torch.from_numpy(edge_index_np).long(),
        "fastrp":         fastrp_t,                                      # [N, 64, 1]
        "x_delays":       torch.from_numpy(x_delays).float(),            # [S, N, 30]
        "x_procurement":  torch.from_numpy(x_procurement).float(),       # [S, N, 30]
        "y_all":          torch.from_numpy(y_delays).float(),            # [S, N]
        "num_nodes":      num_nodes,
        "num_snapshots":  num_snapshots,
        "wc_to_idx":      wc_to_idx,
    }


# =============================================================================
# Snapshot builder
# =============================================================================
def _build_snapshot(
    fastrp: torch.Tensor,
    x_delays: torch.Tensor,
    x_procurement: torch.Tensor,
    s: int,
) -> torch.Tensor:
    """Assemble the [N, 66, P] feature tensor for snapshot *s* on-the-fly.

    Avoids pre-allocating the full [S, N, 66, 30] dataset (~100 GB at scale).

    Args:
        fastrp:        [N, 64, 1]  static graph embeddings
        x_delays:      [S, N, P]   production delay windows
        x_procurement: [S, N, P]   procurement delay windows
        s: snapshot index

    Returns:
        [N, 66, P] tensor ready for the model forward pass.
    """
    p = x_delays.size(2)
    fastrp_exp  = fastrp.expand(-1, -1, p)           # [N, 64, P]
    delay_s     = x_delays[s].unsqueeze(1)            # [N,  1, P]
    procure_s   = x_procurement[s].unsqueeze(1)       # [N,  1, P]
    return torch.cat([fastrp_exp, delay_s, procure_s], dim=1)  # [N, 66, P]


# =============================================================================
# Training
# =============================================================================
def train(data: dict[str, Any]) -> None:
    """Full-batch training loop on the Blackwell GPU."""
    edge_index    = data["edge_index"].to(DEVICE)
    fastrp        = data["fastrp"]         # [N, 64, 1]  -- kept on CPU
    x_delays      = data["x_delays"]       # [S, N, P]   -- kept on CPU
    x_procurement = data["x_procurement"]  # [S, N, P]   -- kept on CPU
    y_all         = data["y_all"]          # [S, N]
    num_snapshots = data["num_snapshots"]

    n_train = int(num_snapshots * config.TRAIN_RATIO)
    n_val = int(num_snapshots * config.VAL_RATIO)

    log.info("Split: train=%d  val=%d  test=%d", n_train, n_val, num_snapshots - n_train - n_val)

    model = ProductionRiskPredictor().to(DEVICE)
    optimizer = AdamW(model.parameters(), lr=config.LEARNING_RATE, weight_decay=config.WEIGHT_DECAY)
    scheduler = CosineAnnealingLR(optimizer, T_max=config.NUM_EPOCHS)
    criterion = nn.GaussianNLLLoss()

    config.CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

    best_val_loss = float("inf")
    patience_counter = 0
    patience_limit = 30

    for epoch in range(1, config.NUM_EPOCHS + 1):
        t0 = time.monotonic()

        model.train()
        train_losses: list[float] = []
        h: torch.Tensor | None = None

        for s in range(n_train):
            x_snap = _build_snapshot(fastrp, x_delays, x_procurement, s).to(DEVICE)
            y_snap = y_all[s].to(DEVICE).unsqueeze(-1)  # [N, 1]

            mean, log_var, h = model(x_snap, edge_index, h=h)
            h = h.detach()

            var = torch.exp(log_var).clamp(min=1e-6)
            loss = criterion(mean, y_snap, var)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
            train_losses.append(loss.item())

        scheduler.step()

        model.eval()
        val_losses: list[float] = []
        h_val: torch.Tensor | None = None

        with torch.no_grad():
            for s in range(n_train, n_train + n_val):
                x_snap = _build_snapshot(fastrp, x_delays, x_procurement, s).to(DEVICE)
                y_snap = y_all[s].to(DEVICE).unsqueeze(-1)
                mean, log_var, h_val = model(x_snap, edge_index, h=h_val)
                var = torch.exp(log_var).clamp(min=1e-6)
                loss = criterion(mean, y_snap, var)
                val_losses.append(loss.item())

        avg_train = np.mean(train_losses) if train_losses else 0.0
        avg_val = np.mean(val_losses) if val_losses else 0.0
        elapsed = time.monotonic() - t0

        log.info(
            "Epoch %3d/%d  |  train_loss=%.4f  val_loss=%.4f  |  lr=%.2e  |  %.1fs",
            epoch, config.NUM_EPOCHS, avg_train, avg_val,
            scheduler.get_last_lr()[0], elapsed,
        )

        if avg_val < best_val_loss:
            best_val_loss = avg_val
            patience_counter = 0
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "val_loss": avg_val,
                    "config": {
                        "in_channels": config.IN_CHANNELS,
                        "hidden_dim": config.HIDDEN_DIM,
                        "periods": config.PERIODS,
                        "horizon": config.HORIZON,
                    },
                },
                config.CHECKPOINT_PATH,
            )
            log.info("  -> Saved best checkpoint (val_loss=%.4f)", avg_val)
        else:
            patience_counter += 1
            if patience_counter >= patience_limit:
                log.info("Early stopping triggered at epoch %d", epoch)
                break

    log.info("Training complete.  Best val_loss=%.4f", best_val_loss)
    evaluate(data, n_train + n_val)


def evaluate(data: dict[str, Any], test_start_idx: int = 0) -> None:
    """Load best checkpoint and evaluate on the test split."""
    if not config.CHECKPOINT_PATH.exists():
        log.error("No checkpoint found at %s", config.CHECKPOINT_PATH)
        return

    checkpoint = torch.load(config.CHECKPOINT_PATH, map_location=DEVICE, weights_only=False)
    cfg = checkpoint["config"]
    model = ProductionRiskPredictor(
        in_channels=cfg["in_channels"],
        hidden_dim=cfg["hidden_dim"],
        periods=cfg["periods"],
        horizon=cfg["horizon"],
    ).to(DEVICE)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    edge_index    = data["edge_index"].to(DEVICE)
    fastrp        = data["fastrp"]
    x_delays      = data["x_delays"]
    x_procurement = data["x_procurement"]
    y_all         = data["y_all"]
    num_snapshots = data["num_snapshots"]
    log.info(
        "Evaluating on %d test snapshots (indices %d–%d)",
        num_snapshots - test_start_idx, test_start_idx, num_snapshots - 1,
    )

    criterion = nn.GaussianNLLLoss()
    mae_fn = nn.L1Loss()
    test_losses: list[float] = []
    test_maes: list[float] = []
    h: torch.Tensor | None = None

    with torch.no_grad():
        for s in range(test_start_idx, num_snapshots):
            x_snap = _build_snapshot(fastrp, x_delays, x_procurement, s).to(DEVICE)
            y_snap = y_all[s].to(DEVICE).unsqueeze(-1)
            mean, log_var, h = model(x_snap, edge_index, h=h)
            var = torch.exp(log_var).clamp(min=1e-6)
            loss = criterion(mean, y_snap, var)
            mae = mae_fn(mean, y_snap)
            test_losses.append(loss.item())
            test_maes.append(mae.item())

    if test_losses:
        log.info(
            "Test  |  GaussianNLL=%.4f  MAE=%.2f minutes  |  %d snapshots",
            np.mean(test_losses),
            np.mean(test_maes),
            len(test_losses),
        )
    else:
        log.warning("No test snapshots available")


# =============================================================================
# CLI
# =============================================================================
def main() -> None:
    parser = argparse.ArgumentParser(description="ProcureIQ Production Risk Predictor")
    parser.add_argument("--evaluate", action="store_true", help="Evaluate checkpoint only")
    args = parser.parse_args()

    extractor = Neo4jDataExtractor(config.NEO4J_URI, config.NEO4J_USER, config.NEO4J_PASSWORD)
    try:
        data = build_dataset(extractor)
    finally:
        extractor.close()

    if args.evaluate:
        n_train = int(data["num_snapshots"] * config.TRAIN_RATIO)
        n_val   = int(data["num_snapshots"] * config.VAL_RATIO)
        evaluate(data, test_start_idx=n_train + n_val)
    else:
        train(data)


if __name__ == "__main__":
    main()
