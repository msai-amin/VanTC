#!/usr/bin/env python3
"""
VanTC -- Causal Delay Predictor (A3T-GCN with Uncertainty)
==========================================================
Spatio-Temporal Graph Neural Network that predicts transit delay propagation
20 minutes into the future, trained **full-batch** on the DGX Spark's 128 GB
unified memory (no neighbour sampling required).

Architecture
------------
  Input  -> A3T-GCN (Attention Temporal GCN)  ->  dual-head FC
  [num_nodes, in_channels, periods]               mean  [num_nodes, horizon]
                                                  log_var [num_nodes, horizon]

Loss: GaussianNLLLoss (jointly optimises mean and variance).

Data pipeline
-------------
1. Read static graph topology (Stop->Stop) and FastRP embeddings from Neo4j.
2. Read sliding-window delay tensors from the Observation temporal chain.
3. Assemble a full-batch ``Data`` object and move it to the Blackwell GPU.
4. Train for ``config.NUM_EPOCHS`` epochs; checkpoint the best model.

Usage:
    # Inside NGC container or Dockerfile.train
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
        "Or build the training Docker image:  docker build -f Dockerfile.train -t vantc-train ."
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
log = logging.getLogger("vantc.model")

# =============================================================================
# Device selection (Grace Blackwell unified memory)
# =============================================================================
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
log.info("Using device: %s", DEVICE)
if DEVICE.type == "cuda":
    log.info(
        "GPU: %s  |  CUDA %s  |  Memory: %.1f GB",
        torch.cuda.get_device_name(0),
        torch.version.cuda,
        torch.cuda.get_device_properties(0).total_mem / 1e9,
    )


# =============================================================================
# Model Definition
# =============================================================================
class CausalDelayPredictor(nn.Module):
    """
    A3T-GCN with dual-head output for probabilistic delay prediction.

    Parameters
    ----------
    in_channels : int
        Number of input features per node per timestep.
        Default = ``config.FASTRP_DIM + 1`` (FastRP embedding + delay value).
    hidden_dim : int
        Hidden dimension of the A3T-GCN recurrent layer.
    periods : int
        Number of historical timesteps in the sliding window.
    horizon : int
        Number of future steps to predict (default 1 = T+20 min).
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
        Forward pass.

        Parameters
        ----------
        x : Tensor [num_nodes, in_channels, periods]
        edge_index : Tensor [2, num_edges]
        edge_weight : Tensor [num_edges] or None
        h : Tensor [num_nodes, hidden_dim] or None  (previous hidden state)

        Returns
        -------
        mean : Tensor [num_nodes, horizon]
        log_var : Tensor [num_nodes, horizon]
        h_new : Tensor [num_nodes, hidden_dim]  (hidden state for next call)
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
    Reads the transit graph from Neo4j and assembles PyTorch tensors.

    1. Static topology: ``(:Stop)-[:CONNECTED_TO]->(:Stop)`` edge index.
    2. FastRP embeddings: pre-computed via Neo4j GDS and written to Stop nodes.
    3. Temporal delay windows: sliding-window delay values from Observations.
    """

    def __init__(self, uri: str, user: str, password: str):
        self.driver = GraphDatabase.driver(uri, auth=(user, password))

    def close(self) -> None:
        self.driver.close()

    # ----- Static graph ---------------------------------------------------
    def get_edge_index(self) -> tuple[np.ndarray, dict[str, int]]:
        """
        Return (edge_index [2, E], stop_id_to_idx mapping).
        """
        with self.driver.session() as session:
            # Fetch all stops to build a deterministic id->index mapping.
            result = session.run("MATCH (s:Stop) RETURN s.stop_id AS sid ORDER BY s.stop_id")
            stop_ids = [r["sid"] for r in result]

        sid_to_idx = {sid: i for i, sid in enumerate(stop_ids)}

        with self.driver.session() as session:
            result = session.run(
                """
                MATCH (s1:Stop)-[:CONNECTED_TO]->(s2:Stop)
                RETURN s1.stop_id AS src, s2.stop_id AS dst
                """
            )
            edges = [(sid_to_idx[r["src"]], sid_to_idx[r["dst"]]) for r in result
                     if r["src"] in sid_to_idx and r["dst"] in sid_to_idx]

        if not edges:
            log.warning("No CONNECTED_TO edges found; returning empty edge index")
            return np.zeros((2, 0), dtype=np.int64), sid_to_idx

        src, dst = zip(*edges)
        edge_index = np.array([src, dst], dtype=np.int64)
        return edge_index, sid_to_idx

    # ----- FastRP embeddings ----------------------------------------------
    def compute_fastrp_embeddings(self, dim: int = config.FASTRP_DIM) -> None:
        """
        Project the Stop graph into GDS and run FastRP, writing embeddings
        back to Stop nodes as a ``fastrp`` property.
        """
        with self.driver.session() as session:
            # Drop any existing projection with the same name.
            session.run(
                "CALL gds.graph.drop('stop_graph', false) YIELD graphName RETURN graphName"
            )
            # Project
            session.run(
                """
                CALL gds.graph.project(
                    'stop_graph',
                    'Stop',
                    'CONNECTED_TO'
                )
                """
            )
            # Run FastRP and write embeddings to the database.
            session.run(
                """
                CALL gds.fastRP.write(
                    'stop_graph',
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
        log.info("FastRP embeddings (dim=%d) written to :Stop nodes", dim)

    def get_fastrp_embeddings(self, sid_to_idx: dict[str, int]) -> np.ndarray:
        """
        Read FastRP embeddings from Stop nodes.

        Returns
        -------
        embeddings : ndarray [num_nodes, fastrp_dim]
        """
        num_nodes = len(sid_to_idx)
        dim = config.FASTRP_DIM
        embeddings = np.zeros((num_nodes, dim), dtype=np.float32)

        with self.driver.session() as session:
            result = session.run(
                "MATCH (s:Stop) WHERE s.fastrp IS NOT NULL "
                "RETURN s.stop_id AS sid, s.fastrp AS emb"
            )
            for r in result:
                idx = sid_to_idx.get(r["sid"])
                if idx is not None and r["emb"] is not None:
                    embeddings[idx, :] = np.array(r["emb"][:dim], dtype=np.float32)

        log.info("Loaded FastRP embeddings for %d / %d stops", np.count_nonzero(embeddings.sum(1)), num_nodes)
        return embeddings

    # ----- Temporal delay windows -----------------------------------------
    def get_delay_windows(
        self,
        sid_to_idx: dict[str, int],
        window_minutes: int = config.PERIODS,
        horizon_minutes: int = 20,
    ) -> tuple[np.ndarray, np.ndarray, list[int]]:
        """
        Extract sliding-window delay features and targets from Observations.

        For each distinct timestamp T in the observation timeline:
          - Feature: delay values at [T-window_minutes ... T-1] for every stop.
          - Target:  delay value at T + horizon_minutes for every stop.

        Returns
        -------
        x_delays : ndarray [num_snapshots, num_nodes, window_minutes]
            Delay feature windows (NaN-filled where data is missing).
        y_delays : ndarray [num_snapshots, num_nodes]
            Target delays at T + horizon_minutes.
        timestamps : list[int]
            The reference timestamps for each snapshot.
        """
        num_nodes = len(sid_to_idx)

        with self.driver.session() as session:
            # Gather all observations with delay information.
            result = session.run(
                """
                MATCH (obs:Observation)
                WHERE obs.delay_s IS NOT NULL AND obs.stop_id IS NOT NULL
                RETURN obs.stop_id AS sid, obs.timestamp AS ts, obs.delay_s AS delay
                ORDER BY obs.timestamp
                """
            )
            records = [(r["sid"], r["ts"], r["delay"]) for r in result]

        if not records:
            log.warning("No delay observations found; returning empty tensors")
            return (
                np.zeros((0, num_nodes, window_minutes), dtype=np.float32),
                np.zeros((0, num_nodes), dtype=np.float32),
                [],
            )

        # Bin observations into 1-minute buckets.
        min_ts = min(r[1] for r in records)
        max_ts = max(r[1] for r in records)
        num_minutes = (max_ts - min_ts) // 60 + 1

        # delay_grid[minute_idx, node_idx] = delay_s  (NaN if missing)
        delay_grid = np.full((num_minutes, num_nodes), np.nan, dtype=np.float32)
        for sid, ts, delay in records:
            idx = sid_to_idx.get(sid)
            if idx is not None:
                minute_idx = (ts - min_ts) // 60
                if 0 <= minute_idx < num_minutes:
                    delay_grid[minute_idx, idx] = delay

        # Forward-fill NaN values per node (last observation carried forward).
        for col in range(num_nodes):
            last_valid = np.nan
            for row in range(num_minutes):
                if np.isnan(delay_grid[row, col]):
                    delay_grid[row, col] = last_valid
                else:
                    last_valid = delay_grid[row, col]

        # Build sliding-window samples.
        horizon_steps = horizon_minutes  # 1-minute resolution
        x_list: list[np.ndarray] = []
        y_list: list[np.ndarray] = []
        ts_list: list[int] = []

        for t in range(window_minutes, num_minutes - horizon_steps):
            x_window = delay_grid[t - window_minutes : t, :]  # [window, nodes]
            y_target = delay_grid[t + horizon_steps, :]        # [nodes]
            x_list.append(x_window.T)  # -> [nodes, window]
            y_list.append(y_target)
            ts_list.append(min_ts + t * 60)

        if not x_list:
            return (
                np.zeros((0, num_nodes, window_minutes), dtype=np.float32),
                np.zeros((0, num_nodes), dtype=np.float32),
                [],
            )

        x_delays = np.stack(x_list, axis=0)  # [snapshots, nodes, window]
        y_delays = np.stack(y_list, axis=0)   # [snapshots, nodes]

        log.info(
            "Built %d training snapshots  (nodes=%d, window=%d, horizon=%d)",
            len(x_list), num_nodes, window_minutes, horizon_minutes,
        )
        return x_delays, y_delays, ts_list


# =============================================================================
# Dataset assembly
# =============================================================================
def build_dataset(extractor: Neo4jDataExtractor) -> dict[str, Any]:
    """
    Pull all data from Neo4j and assemble tensors for training.

    Returns a dict with keys:
        edge_index, x_all, y_all, num_nodes, num_snapshots, sid_to_idx
    """
    # 1. Topology
    edge_index_np, sid_to_idx = extractor.get_edge_index()
    num_nodes = len(sid_to_idx)
    log.info("Graph: %d stops, %d edges", num_nodes, edge_index_np.shape[1])

    # 2. FastRP embeddings  (run once, cached in DB)
    extractor.compute_fastrp_embeddings(dim=config.FASTRP_DIM)
    fastrp = extractor.get_fastrp_embeddings(sid_to_idx)  # [N, 64]

    # 3. Delay windows
    x_delays, y_delays, timestamps = extractor.get_delay_windows(sid_to_idx)
    # x_delays: [S, N, 30]   y_delays: [S, N]

    if x_delays.shape[0] == 0:
        log.error("No training data available. Run the ingestion script first.")
        sys.exit(1)

    num_snapshots = x_delays.shape[0]

    # 4. Combine FastRP + delay into per-snapshot feature tensor.
    #    Target shape: [S, N, in_channels, periods]
    #    - For each snapshot s, each node n, each timestep t:
    #      features = [fastrp_0 .. fastrp_63, delay_t]  (65 features)
    # Broadcast FastRP across time:  [N, 64] -> [S, N, 64, 30]
    fastrp_broadcast = np.tile(
        fastrp[:, :, np.newaxis], (num_snapshots, 1, 1, config.PERIODS)
    )  # [S, N, 64, 30]  (first dim broadcast via tile)
    # Actually: tile expects the full shape.  Let's be explicit:
    fastrp_expanded = np.broadcast_to(
        fastrp[np.newaxis, :, :, np.newaxis],
        (num_snapshots, num_nodes, config.FASTRP_DIM, config.PERIODS),
    ).copy()  # [S, N, 64, 30]

    # Delay features: [S, N, 30] -> [S, N, 1, 30]
    delay_expanded = x_delays[:, :, np.newaxis, :]  # [S, N, 1, 30]

    # Concatenate along feature axis: [S, N, 65, 30]
    x_all = np.concatenate([fastrp_expanded, delay_expanded], axis=2).astype(np.float32)

    # Replace remaining NaNs with 0 (stops without observations).
    np.nan_to_num(x_all, copy=False, nan=0.0)
    np.nan_to_num(y_delays, copy=False, nan=0.0)

    return {
        "edge_index": torch.from_numpy(edge_index_np).long(),
        "x_all": torch.from_numpy(x_all).float(),           # [S, N, C, P]
        "y_all": torch.from_numpy(y_delays).float(),         # [S, N]
        "num_nodes": num_nodes,
        "num_snapshots": num_snapshots,
        "sid_to_idx": sid_to_idx,
    }


# =============================================================================
# Training
# =============================================================================
def train(data: dict[str, Any]) -> None:
    """Full-batch training loop on the Blackwell GPU."""
    edge_index = data["edge_index"].to(DEVICE)
    x_all = data["x_all"]      # [S, N, C, P]  -- kept on CPU, moved per-snapshot
    y_all = data["y_all"]      # [S, N]

    num_snapshots = data["num_snapshots"]

    # Train / val / test split (temporal: early -> train, mid -> val, late -> test)
    n_train = int(num_snapshots * config.TRAIN_RATIO)
    n_val = int(num_snapshots * config.VAL_RATIO)

    log.info(
        "Split: train=%d  val=%d  test=%d",
        n_train, n_val, num_snapshots - n_train - n_val,
    )

    model = CausalDelayPredictor().to(DEVICE)
    optimizer = AdamW(model.parameters(), lr=config.LEARNING_RATE, weight_decay=config.WEIGHT_DECAY)
    scheduler = CosineAnnealingLR(optimizer, T_max=config.NUM_EPOCHS)
    criterion = nn.GaussianNLLLoss()

    # Ensure checkpoint directory exists.
    config.CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

    best_val_loss = float("inf")
    patience_counter = 0
    patience_limit = 30  # early stopping patience

    for epoch in range(1, config.NUM_EPOCHS + 1):
        t0 = time.monotonic()

        # ---- Training ----
        model.train()
        train_losses: list[float] = []
        h: torch.Tensor | None = None

        for s in range(n_train):
            # Full-batch: move entire snapshot to GPU.
            # x_all[s] shape: [N, C, P]
            x_snap = x_all[s].to(DEVICE)
            y_snap = y_all[s].to(DEVICE).unsqueeze(-1)  # [N, 1]

            mean, log_var, h = model(x_snap, edge_index, h=h)
            # Detach hidden state to avoid backprop through entire history.
            h = h.detach()

            # GaussianNLLLoss expects var (not log_var).
            var = torch.exp(log_var).clamp(min=1e-6)
            loss = criterion(mean, y_snap, var)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()

            train_losses.append(loss.item())

        scheduler.step()

        # ---- Validation ----
        model.eval()
        val_losses: list[float] = []
        h_val: torch.Tensor | None = None

        with torch.no_grad():
            for s in range(n_train, n_train + n_val):
                x_snap = x_all[s].to(DEVICE)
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
            epoch,
            config.NUM_EPOCHS,
            avg_train,
            avg_val,
            scheduler.get_last_lr()[0],
            elapsed,
        )

        # Checkpoint best model.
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

    # ---- Test evaluation ----
    evaluate(data, n_train + n_val)


def evaluate(data: dict[str, Any], test_start_idx: int = 0) -> None:
    """Load best checkpoint and evaluate on the test split."""
    if not config.CHECKPOINT_PATH.exists():
        log.error("No checkpoint found at %s", config.CHECKPOINT_PATH)
        return

    checkpoint = torch.load(config.CHECKPOINT_PATH, map_location=DEVICE, weights_only=False)
    model_cfg = checkpoint["config"]
    model = CausalDelayPredictor(
        in_channels=model_cfg["in_channels"],
        hidden_dim=model_cfg["hidden_dim"],
        periods=model_cfg["periods"],
        horizon=model_cfg["horizon"],
    ).to(DEVICE)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    edge_index = data["edge_index"].to(DEVICE)
    x_all = data["x_all"]
    y_all = data["y_all"]
    num_snapshots = data["num_snapshots"]

    criterion = nn.GaussianNLLLoss()
    mae_fn = nn.L1Loss()
    test_losses: list[float] = []
    test_maes: list[float] = []
    h: torch.Tensor | None = None

    with torch.no_grad():
        for s in range(test_start_idx, num_snapshots):
            x_snap = x_all[s].to(DEVICE)
            y_snap = y_all[s].to(DEVICE).unsqueeze(-1)

            mean, log_var, h = model(x_snap, edge_index, h=h)
            var = torch.exp(log_var).clamp(min=1e-6)
            loss = criterion(mean, y_snap, var)
            mae = mae_fn(mean, y_snap)
            test_losses.append(loss.item())
            test_maes.append(mae.item())

    if test_losses:
        log.info(
            "Test  |  GaussianNLL=%.4f  MAE=%.2f seconds  |  %d snapshots",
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
    parser = argparse.ArgumentParser(description="VanTC A3T-GCN Trainer")
    parser.add_argument("--evaluate", action="store_true", help="Evaluate checkpoint only")
    args = parser.parse_args()

    extractor = Neo4jDataExtractor(config.NEO4J_URI, config.NEO4J_USER, config.NEO4J_PASSWORD)
    try:
        data = build_dataset(extractor)
    finally:
        extractor.close()

    if args.evaluate:
        evaluate(data)
    else:
        train(data)


if __name__ == "__main__":
    main()
