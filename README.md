# ProcureIQ — Production & Procurement Schedule Risk Intelligence

*Predict which work orders will miss their due dates before it happens.*

A production-grade digital twin of a discrete manufacturing plant.  Causal delay
propagation — from supplier PO lateness through material shortages to work-centre
bottlenecks — is modelled as a spatio-temporal knowledge graph and predicted
20–30 minutes ahead using an **A3T-GCN** on **NVIDIA DGX Spark**
(Grace Blackwell GB10, ARM64, 128 GB Unified Memory).

```
┌──────────────────────┐   work orders    ┌─────────────────┐   FastRP    ┌────────────────────┐
│  ERP Simulator       │  purchase orders │  Neo4j          │ ──────────► │  A3T-GCN           │
│  (simulate_erp.py)   │ ───────────────► │  Temporal Graph  │  prod &    │  (PyTorch / PyG)   │
│  MRP · BOM · routing │                  │  work centres    │  procure   └────────┬───────────┘
└──────────────────────┘                  │  suppliers · POs │   windows           │
                                          └─────────────────┘             checkpoint│
                                                   │                                │
                                          live events                               ▼
                                                   │                  ┌─────────────────────────┐
                                                   └─────────────────►│  Streamlit Dashboard     │
                                                                      │  • Utilization heatmap   │
                                                                      │  • WO risk scatter       │
                                                                      │  • Procurement risk table│
                                                                      │  • Cone of Uncertainty   │
                                                                      └─────────────────────────┘
```

---

## Prerequisites

| Component | Requirement |
|-----------|-------------|
| Hardware  | NVIDIA DGX Spark (Grace Blackwell GB10) — or any ARM64 + CUDA system |
| Docker    | Docker Engine 24+ with NVIDIA Container Toolkit |
| Python    | 3.11+ |

No external API keys required — the simulator generates all data locally.

---

## Quick Start

### 1. Clone and configure

```bash
cd /path/to/ProcureIQ
cp .env.example .env
# Edit .env if you need non-default Neo4j credentials
```

### 2. Start Neo4j

```bash
docker compose up -d
docker compose ps          # wait until 'healthy'
```

Neo4j Browser at http://localhost:7474 (default: `neo4j` / `procureiq_2026`).

### 3. Install Python dependencies

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

### 4. Phase 1 — Bootstrap & stream ERP data

```bash
# Bootstrap static layer only (work centres, lines, suppliers, materials):
python simulate_erp.py --seed-only

# Then start continuous simulation (Ctrl-C to stop):
python simulate_erp.py

# Or generate a single batch for testing:
python simulate_erp.py --once
```

The simulator writes two types of temporal records to Neo4j every 30 seconds:
- **WorkOrderEvents** — production progress at each work centre, including
  delay (minutes), utilization, setup/run times, and event type
  (STANDARD / BREAKDOWN / MATERIAL_SHORTAGE / REWORK / SETUP_OVERAGE)
- **PurchaseOrders** — supplier delivery records with OTIF status and
  delay (days), causally linked to the materials they supply

### 5. Phase 2 — Train the GNN

**Option A: Inside NGC container (recommended for GPU training)**

```bash
docker build -f Dockerfile.train -t procureiq-train .

docker run --gpus all -it --rm \
    --shm-size=64g \
    --network=host \
    -v $(pwd):/workspace/procureiq \
    -v $(pwd)/checkpoints:/workspace/procureiq/checkpoints \
    --env-file .env \
    -w /workspace/procureiq \
    procureiq-train python model_gnn.py
```

**Option B: Native**

```bash
pip install -r requirements-train.txt
python model_gnn.py
```

Best model saved to `checkpoints/best_model.pt`.

### 6. Phase 3 — Launch the dashboard

```bash
streamlit run dashboard.py
```

Open http://localhost:8501.

---

## Project Structure

```
ProcureIQ/
├── docker-compose.yml       # Neo4j 2026.01 (ARM64), GDS + APOC plugins
├── Dockerfile.train         # NGC PyTorch container + PyG for GPU training
├── .env.example             # Environment variable template
├── config.py                # Shared configuration (reads from .env)
├── requirements.txt         # Simulation + dashboard + inference deps
├── requirements-train.txt   # Training deps (NGC container)
├── simulate_erp.py          # Phase 1: synthetic ERP data generator → Neo4j
├── model_gnn.py             # Phase 2: A3T-GCN training loop
├── dashboard.py             # Phase 3: Streamlit production floor dashboard
└── README.md
```

---

## Domain Model

### Production Process

The simulator models **discrete manufacturing** following standard ERP/MES concepts:

| Concept | Implementation |
|---------|----------------|
| **Bill of Materials (BOM)** | Each ProductionLine maps to an ordered routing through 4–7 WorkCenters |
| **Work Order lifecycle** | PLANNED → RELEASED → IN_PROGRESS → ON_HOLD → COMPLETED |
| **Routing** | `(:WorkCenter)-[:ROUTES_TO]->(:WorkCenter)` sequential edges |
| **Capacity** | Each WorkCenter has `capacity_units_per_hour` and `setup_time_min` |
| **OEE components** | `utilization` (Performance), `scrap_qty` (Quality), `event_type` (Availability) |
| **Bottleneck detection** | High delay + high utilization nodes = Theory of Constraints constraint |
| **Schedule adherence** | GNN predicts `delay_minutes` at T+30; OTIF tracked as KPI |

Event types that contribute to production delay:

| Event Type | Source | Typical Delay |
|------------|--------|---------------|
| `STANDARD` | Normal production variance | 0–30 min |
| `BREAKDOWN` | Machine downtime (5% prob) | 60–180 min |
| `MATERIAL_SHORTAGE` | Late PO for a consumed material | 30–120 min |
| `REWORK` | Quality failure | 25–65 min |
| `SETUP_OVERAGE` | Setup longer than planned | 10–40 min |

### Procurement Process

The simulator models the **purchase-to-pay** cycle:

| Concept | Implementation |
|---------|----------------|
| **PR → PO** | WorkOrders trigger material demand; POs are raised against approved suppliers |
| **Supplier performance** | `reliability_score` (0–1) drives log-normal delay distribution |
| **Lead time** | Per-supplier `avg_lead_time_days`; actual = promised ± delay |
| **OTIF status** | `DELIVERED` (on time) / `AT_RISK` (delay 0–2 days) / `LATE` (>2 days) |
| **Single-source risk** | Materials with only one approved supplier are high-risk |
| **Causal link** | Late PO → `MATERIAL_SHORTAGE` event at consuming WorkCenter |
| **Spend analytics** | PO value by supplier category surfaced in dashboard |

---

## Graph Schema (Neo4j)

### Static layer (bootstrapped from `--seed-only`)

```
(:WorkCenter {id, name, type, department,
              capacity_units_per_hour, setup_time_min})
(:ProductionLine {id, name, product_family})
(:WorkCenter)-[:ROUTES_TO {sequence}]->(:WorkCenter)
(:ProductionLine)-[:USES {sequence}]->(:WorkCenter)
(:Supplier {id, name, category, reliability_score, avg_lead_time_days})
(:Material {id, name, type, unit_of_measure, reorder_point, safety_stock})
(:Supplier)-[:SUPPLIES]->(:Material)
```

### Temporal layer (append-only)

```
(:WorkOrder {id, product_id, quantity, due_date, priority, status})
(:WorkOrderEvent {timestamp, work_center_id, status, delay_minutes,
                  utilization, setup_time_actual, run_time_actual,
                  scrap_qty, event_type})
(:WorkOrder)-[:HAS_EVENT]->(:WorkOrderEvent)
(:WorkOrderEvent)-[:NEXT]->(:WorkOrderEvent)        # temporal chain
(:WorkOrderEvent)-[:AT_WORK_CENTER]->(:WorkCenter)  # spatial anchor
(:PurchaseOrder {id, promised_date, actual_date, delay_days,
                 quantity, status, unit_price})
(:WorkOrder)-[:CONSUMES]->(:Material)
(:PurchaseOrder)-[:PROCURES]->(:Material)
(:PurchaseOrder)-[:FROM]->(:Supplier)
```

---

## GNN Architecture

| Parameter | Value |
|-----------|-------|
| Architecture | A3T-GCN (Attention Temporal Graph Convolutional Network) |
| Input features | **66** = 64 FastRP + 1 production delay (min) + 1 procurement delay (days) |
| Periods | 30 (30-minute sliding window at 1-min resolution) |
| Hidden dim | 128 |
| Output | Mean delay + Log-variance (dual-head — point estimate + schedule risk) |
| Prediction horizon | T+30 minutes |
| Loss | GaussianNLLLoss (jointly optimises mean and variance) |
| Training | Full-batch on 128 GB unified memory (no neighbour sampling) |

The **procurement delay feature** (channel 65) feeds the upstream supply-chain
signal directly into the spatio-temporal model.  When a supplier is running late
on a PO, that signal propagates through the graph to the consuming work centres,
raising their predicted delay and widening the uncertainty cone.

---

## DGX Spark Optimisations

- **No subgraph sampling**: The entire factory graph (~20 work centres, ~30 routing
  edges) fits trivially in 128 GB.  Full-batch training sees the complete routing
  topology every epoch.
- **Zero-copy tensor transfers**: On Grace Blackwell's unified memory architecture,
  `tensor.to('cuda')` has near-zero overhead — no PCIe bottleneck.
- **NGC container**: `nvcr.io/nvidia/pytorch:24.08-py3` ships with CUDA and PyTorch
  pre-built for the Blackwell GPU (ARM64 native).
- **Neo4j memory tuning**: 16 GB heap + 48 GB page cache (see `docker-compose.yml`).

---

## Dashboard Features

| Panel | Description |
|-------|-------------|
| **Work Center Scatter** | Utilization vs avg delay; bubble size = event volume; reference lines at 85% utilization and 30-min delay threshold |
| **Work Order Risk Bar** | Max delay per WO in the last hour, colour-coded by priority (CRITICAL / HIGH / MEDIUM / LOW) |
| **Procurement Risk Table** | Late and at-risk POs sorted by delay; columns: supplier, reliability score, affected work orders |
| **Cone of Uncertainty** | Selected work order's observed delays + GNN-predicted delays at downstream routing steps; polygon width ∝ √variance |
| **KPI Sidebar** | Active WOs, at-risk events, late POs, OTIF rate; auto-refresh toggle |

---

## License

Provided for educational and portfolio purposes.
