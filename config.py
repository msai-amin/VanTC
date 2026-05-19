"""
ProcureIQ -- Shared Configuration
Reads settings from environment variables (.env file) with sensible defaults.
"""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

_PROJECT_ROOT = Path(__file__).resolve().parent
load_dotenv(_PROJECT_ROOT / ".env")

# =============================================================================
# Neo4j
# =============================================================================
NEO4J_URI: str = os.getenv("NEO4J_URI", "bolt://localhost:7687")
NEO4J_USER: str = os.getenv("NEO4J_USER", "neo4j")
NEO4J_PASSWORD: str = os.getenv("NEO4J_PASSWORD", "procureiq_2026")

# =============================================================================
# ERP Simulation
# =============================================================================
SIM_SEED: int = int(os.getenv("SIM_SEED", "42"))
SIM_INTERVAL_S: int = int(os.getenv("SIM_INTERVAL_S", "30"))

# Static topology dimensions
SIM_WORK_CENTER_COUNT: int = int(os.getenv("SIM_WORK_CENTER_COUNT", "20"))
SIM_PRODUCTION_LINE_COUNT: int = int(os.getenv("SIM_PRODUCTION_LINE_COUNT", "5"))
SIM_SUPPLIER_COUNT: int = int(os.getenv("SIM_SUPPLIER_COUNT", "15"))
SIM_MATERIAL_COUNT: int = int(os.getenv("SIM_MATERIAL_COUNT", "50"))

# Work order arrival rate (Poisson lambda: expected WOs per sim cycle)
SIM_WO_ARRIVAL_RATE: float = float(os.getenv("SIM_WO_ARRIVAL_RATE", "3.0"))

# Probability of a machine breakdown event per work center per cycle
SIM_BREAKDOWN_PROB: float = float(os.getenv("SIM_BREAKDOWN_PROB", "0.05"))

# =============================================================================
# GNN Model Hyper-parameters
# =============================================================================
FASTRP_DIM: int = 64                       # FastRP embedding dimensionality
PROCUREMENT_FEATURE_DIM: int = 1           # avg PO delay per work center
IN_CHANNELS: int = FASTRP_DIM + 1 + PROCUREMENT_FEATURE_DIM  # 66 total
HIDDEN_DIM: int = 128                      # A3T-GCN hidden size
PERIODS: int = 30                          # Sliding window: 30 x 1-min snapshots
HORIZON: int = 1                           # Predict delay at T+30 minutes
LEARNING_RATE: float = 1e-3
WEIGHT_DECAY: float = 1e-4
NUM_EPOCHS: int = 200
TRAIN_RATIO: float = 0.7
VAL_RATIO: float = 0.15                    # remaining 0.15 for test

# =============================================================================
# Paths
# =============================================================================
CHECKPOINT_DIR: Path = _PROJECT_ROOT / os.getenv("MODEL_CHECKPOINT_DIR", "checkpoints")
CHECKPOINT_PATH: Path = _PROJECT_ROOT / os.getenv(
    "MODEL_CHECKPOINT_PATH", "checkpoints/best_model.pt"
)

# =============================================================================
# Cone-of-Uncertainty visualisation
# =============================================================================
CONE_SCALE_FACTOR: float = 0.5    # Multiplier: variance -> bar width in minutes
CONE_OPACITY: int = 80
PREDICTION_STEPS: int = 10        # Downstream work centers to visualise
