# VanTC -- Digital Twin of Vancouver Transit

Causal delay-propagation prediction using a Spatio-Temporal Graph Neural Network
(A3T-GCN) on **NVIDIA DGX Spark** (Grace Blackwell GB10, ARM64, 128 GB Unified Memory).

```
┌──────────────────┐     protobuf     ┌─────────────────┐     FastRP      ┌────────────────┐
│  TransLink       │ ───────────────► │  Neo4j          │ ─────────────►  │  A3T-GCN       │
│  GTFS-RT API     │                  │  Temporal Graph  │    delay        │  (PyTorch/PyG) │
└──────────────────┘                  └─────────────────┘    windows      └───────┬────────┘
                                            │                                     │
                                       live positions                       checkpoint
                                            │                                     │
                                            ▼                                     ▼
                                      ┌──────────────────────────────────────────────┐
                                      │  Streamlit Dashboard                         │
                                      │  PyDeck: ScatterplotLayer + PolygonLayer     │
                                      │  "Cone of Uncertainty"                       │
                                      └──────────────────────────────────────────────┘
```

---

## Prerequisites

| Component | Requirement |
|-----------|-------------|
| Hardware  | NVIDIA DGX Spark (Grace Blackwell GB10) -- or any ARM64 + CUDA system |
| Docker    | Docker Engine 24+ with NVIDIA Container Toolkit |
| Python    | 3.11+ |
| API Keys  | [TransLink Open API](https://developer.translink.ca/account/register), [Mapbox](https://account.mapbox.com/) |

---

## Quick Start

### 1. Clone and configure

```bash
cd /path/to/VanTC
cp .env.example .env
# Edit .env -- fill in TRANSLINK_API_KEY, NEO4J_PASSWORD, MAPBOX_TOKEN
```

### 2. Start Neo4j

```bash
docker compose up -d
# Wait for healthy status:
docker compose ps
```

Neo4j Browser is available at http://localhost:7474 (default login: `neo4j` / password from `.env`).

### 3. Install Python dependencies

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 4. Phase 1 -- Ingest TransLink data

```bash
# Continuous polling (Ctrl-C to stop):
python ingest_translink.py

# Single poll for testing:
python ingest_translink.py --once
```

The ingestion script creates the temporal graph in Neo4j:
- `(:Vehicle)-[:OBSERVED]->(:Observation)-[:NEXT]->(:Observation)`
- `(:Observation)-[:AT_STOP]->(:Stop)`
- `(:Route)-[:SERVES]->(:Stop)`
- `(:Stop)-[:CONNECTED_TO]->(:Stop)`

### 5. Phase 2 -- Train the GNN

**Option A: Inside NGC container (recommended for GPU training)**

```bash
# Build the training image
docker build -f Dockerfile.train -t vantc-train .

# Train on the Blackwell GPU (full-batch, no sampling)
docker run --gpus all -it --rm \
    --shm-size=64g \
    --network=host \
    -v $(pwd):/workspace/vantc \
    -v $(pwd)/checkpoints:/workspace/vantc/checkpoints \
    --env-file .env \
    -w /workspace/vantc \
    vantc-train python model_gnn.py
```

**Option B: Native (if PyTorch + PyG are installed locally)**

```bash
pip install -r requirements-train.txt
python model_gnn.py
```

The best model is saved to `checkpoints/best_model.pt`.

### 6. Phase 3 -- Launch the dashboard

```bash
streamlit run dashboard.py
```

Open http://localhost:8501.  Select a bus from the sidebar to see its
predicted delay Cone of Uncertainty.

---

## Project Structure

```
VanTC/
├── docker-compose.yml       # Neo4j 2026.01.3 (ARM64), GDS + APOC plugins
├── Dockerfile.train         # NGC PyTorch container + PyG for training
├── .env.example             # Environment variable template
├── .gitignore
├── config.py                # Shared configuration (reads from .env)
├── requirements.txt         # Ingestion + dashboard deps
├── requirements-train.txt   # Training deps (for NGC container)
├── ingest_translink.py      # Phase 1: async GTFS-RT poller -> Neo4j
├── model_gnn.py             # Phase 2: A3T-GCN model + training loop
├── dashboard.py             # Phase 3: Streamlit + PyDeck dashboard
└── README.md
```

---

## Architecture Details

### Graph Schema (Neo4j)

**Static layer** (bootstrapped from GTFS feeds):

- `(:Stop {stop_id, name, lat, lon})` -- transit stops
- `(:Route {route_id, short_name})` -- routes
- `(:Stop)-[:CONNECTED_TO]->(:Stop)` -- sequential stop connectivity
- `(:Route)-[:SERVES {stop_sequence}]->(:Stop)`

**Temporal layer** (append-only, never overwritten):

- `(:Vehicle {vehicle_id, label})`
- `(:Observation {timestamp, lat, lon, speed, delay_s, trip_id, route_id, ...})`
- `(:Vehicle)-[:OBSERVED]->(:Observation)`
- `(:Observation)-[:NEXT]->(:Observation)` -- temporal chain
- `(:Observation)-[:AT_STOP]->(:Stop)` -- spatial anchor

### GNN Model: A3T-GCN with Uncertainty

| Parameter     | Value |
|---------------|-------|
| Architecture  | A3T-GCN (Attention Temporal Graph Convolutional Network) |
| Input features| 65 (64 FastRP embedding dims + 1 delay value) |
| Periods       | 30 (30-minute sliding window at 1-min resolution) |
| Hidden dim    | 128 |
| Output        | Mean delay + Log-variance (dual-head) |
| Horizon       | T+20 minutes |
| Loss          | GaussianNLLLoss (joint mean + variance optimisation) |
| Training      | Full-batch on 128 GB unified memory (no neighbour sampling) |

### DGX Spark Optimisations

- **No subgraph sampling**: The entire Vancouver transit graph (~8K stops, ~15K edges)
  fits in the 128 GB unified memory pool.  Full-batch training sees the complete
  network topology every epoch for maximum accuracy.
- **Zero-copy tensor transfers**: On Grace Blackwell's unified memory architecture,
  `tensor.to('cuda')` has near-zero overhead -- no PCIe bottleneck.
- **NGC container**: `nvcr.io/nvidia/pytorch:24.08-py3` ships with CUDA and
  PyTorch pre-built for the Blackwell GPU (ARM64 native).
- **Neo4j memory tuning**: 16 GB heap + 48 GB page cache leaves ~64 GB for the
  OS, PyTorch, and the Streamlit dashboard.

---

## Cone of Uncertainty

When you select a bus on the dashboard:

1. The system queries Neo4j for the bus's current route and remaining downstream stops.
2. The trained A3T-GCN model predicts **mean delay** and **variance** at each
   downstream stop.
3. A polygon is generated where the **width** at each point is proportional to
   `sqrt(variance)` -- wider means more uncertain.
4. The polygon is rendered via PyDeck's `PolygonLayer` with a green-to-red colour
   gradient (green = confident, red = high uncertainty / cascading network effects).

---

## TransLink API Endpoints

| Feed             | URL |
|------------------|-----|
| TripUpdates      | `https://gtfsapi.translink.ca/v3/gtfsrealtime?apikey={key}` |
| VehiclePositions | `https://gtfsapi.translink.ca/v3/gtfsposition?apikey={key}` |
| ServiceAlerts    | `https://gtfsapi.translink.ca/v3/gtfsalerts?apikey={key}` |

Register for a free API key at https://developer.translink.ca/account/register.

---

## License

This project is provided for educational and research purposes.
TransLink data is subject to [TransLink's Open API Terms of Use](https://developer.translink.ca/).
