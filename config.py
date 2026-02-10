"""
VanTC -- Shared Configuration
Reads settings from environment variables (.env file) with sensible defaults.
"""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

# Load .env file from project root (silently skip if absent)
_PROJECT_ROOT = Path(__file__).resolve().parent
load_dotenv(_PROJECT_ROOT / ".env")

# =============================================================================
# TransLink GTFS-Realtime API
# =============================================================================
TRANSLINK_API_KEY: str = os.getenv("TRANSLINK_API_KEY", "")
TRANSLINK_BASE = "https://gtfsapi.translink.ca/v3"
TRANSLINK_TRIP_UPDATES_URL = f"{TRANSLINK_BASE}/gtfsrealtime?apikey={TRANSLINK_API_KEY}"
TRANSLINK_POSITIONS_URL = f"{TRANSLINK_BASE}/gtfsposition?apikey={TRANSLINK_API_KEY}"
TRANSLINK_ALERTS_URL = f"{TRANSLINK_BASE}/gtfsalerts?apikey={TRANSLINK_API_KEY}"

# Poll interval in seconds (TransLink recommends >= 30s)
POLL_INTERVAL_S: int = int(os.getenv("POLL_INTERVAL_S", "30"))

# =============================================================================
# Neo4j
# =============================================================================
NEO4J_URI: str = os.getenv("NEO4J_URI", "bolt://localhost:7687")
NEO4J_USER: str = os.getenv("NEO4J_USER", "neo4j")
NEO4J_PASSWORD: str = os.getenv("NEO4J_PASSWORD", "vantc_transit_2026")

# =============================================================================
# Mapbox / PyDeck
# =============================================================================
MAPBOX_TOKEN: str = os.getenv("MAPBOX_TOKEN", "")

# Vancouver centre coordinates
MAP_CENTER_LAT: float = 49.2827
MAP_CENTER_LON: float = -123.1207
MAP_DEFAULT_ZOOM: int = 12

# =============================================================================
# GNN Model Hyper-parameters
# =============================================================================
FASTRP_DIM: int = 64                # FastRP embedding dimensionality
IN_CHANNELS: int = FASTRP_DIM + 1   # FastRP + 1 delay feature
HIDDEN_DIM: int = 128               # A3T-GCN hidden size
PERIODS: int = 30                    # Sliding window: 30 x 1-min snapshots
HORIZON: int = 1                     # Predict delay at T+20 minutes
LEARNING_RATE: float = 1e-3
WEIGHT_DECAY: float = 1e-4
NUM_EPOCHS: int = 200
TRAIN_RATIO: float = 0.7
VAL_RATIO: float = 0.15             # remaining 0.15 for test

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
CONE_SCALE_FACTOR: float = 0.0001   # Multiplier: variance -> lateral degrees offset
CONE_OPACITY: int = 80              # 0-255
PREDICTION_STEPS: int = 20          # Number of downstream stops to predict
