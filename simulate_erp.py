#!/usr/bin/env python3
"""
ProcureIQ -- Synthetic ERP Data Generator
==========================================
Simulates a discrete manufacturing plant by generating work orders, work order
events, and purchase orders and persisting them to Neo4j as an append-only
temporal knowledge graph.

The simulation models the causal link between procurement delays and production
schedule adherence: a late purchase order raises the probability of a material-
shortage event at any work center that consumes that material, which in turn
increases production delay at those nodes.

Graph Schema
------------
Static layer (bootstrapped once via --seed-only):

    (:WorkCenter {id, name, type, department,
                  capacity_units_per_hour, setup_time_min})
    (:ProductionLine {id, name, product_family})
    (:WorkCenter)-[:ROUTES_TO {sequence}]->(:WorkCenter)
    (:ProductionLine)-[:USES {sequence}]->(:WorkCenter)
    (:Supplier {id, name, category, reliability_score, avg_lead_time_days})
    (:Material {id, name, type, unit_of_measure, reorder_point, safety_stock})
    (:Supplier)-[:SUPPLIES]->(:Material)

Temporal layer (append-only; each simulation cycle adds new nodes):

    (:WorkOrder {id, product_id, quantity, due_date, priority,
                 release_date, status})
    (:WorkOrderEvent {timestamp, work_center_id, status, delay_minutes,
                      utilization, setup_time_actual, run_time_actual,
                      scrap_qty, event_type})
    (:WorkOrder)-[:HAS_EVENT]->(:WorkOrderEvent)
    (:WorkOrderEvent)-[:NEXT]->(:WorkOrderEvent)
    (:WorkOrderEvent)-[:AT_WORK_CENTER]->(:WorkCenter)
    (:PurchaseOrder {id, promised_date, actual_date, delay_days,
                     quantity, status, unit_price})
    (:WorkOrder)-[:CONSUMES]->(:Material)
    (:PurchaseOrder)-[:PROCURES]->(:Material)
    (:PurchaseOrder)-[:FROM]->(:Supplier)

Usage:
    python simulate_erp.py              # continuous streaming (Ctrl-C to stop)
    python simulate_erp.py --seed-only  # bootstrap static layer only, then exit
    python simulate_erp.py --once       # single simulation cycle, then exit
"""

from __future__ import annotations

import asyncio
import logging
import random
import signal
import sys
import time
import uuid
from datetime import datetime, timedelta, timezone
from typing import Any

import numpy as np
from neo4j import AsyncGraphDatabase

import config

# =============================================================================
# Logging
# =============================================================================
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger("procureiq.simulate")

# =============================================================================
# Graceful shutdown
# =============================================================================
_shutdown = asyncio.Event()


def _handle_signal(sig: int, _frame: Any) -> None:
    log.info("Received %s -- shutting down", signal.Signals(sig).name)
    _shutdown.set()


# =============================================================================
# Static reference data (deterministically generated from seed)
# =============================================================================
WORK_CENTER_TYPES = ["Machining", "Assembly", "Welding", "Painting", "Inspection",
                     "Packaging", "Heat Treatment", "Fabrication"]
DEPARTMENTS = ["Mechanical", "Electronics", "Final Assembly", "Quality", "Logistics"]
PRODUCT_FAMILIES = ["Industrial Pumps", "Control Panels", "Hydraulic Systems",
                    "Pneumatic Actuators", "Drive Systems"]
SUPPLIER_CATEGORIES = ["Raw Materials", "Components", "Sub-assemblies",
                        "Consumables", "Packaging"]
MATERIAL_TYPES = ["Metal Stock", "Electronic Component", "Fastener", "Seal/Gasket",
                  "Hydraulic Fluid", "Paint/Coating", "Cable", "Bearing"]
PRIORITIES = ["CRITICAL", "HIGH", "MEDIUM", "LOW"]
WO_STATUSES = ["PLANNED", "RELEASED", "IN_PROGRESS", "ON_HOLD", "COMPLETED", "CANCELLED"]
EVENT_TYPES = ["STANDARD", "BREAKDOWN", "MATERIAL_SHORTAGE", "REWORK", "SETUP_OVERAGE"]


def _rng(seed: int) -> np.random.Generator:
    return np.random.default_rng(seed)


def build_static_data(seed: int = config.SIM_SEED) -> dict[str, Any]:
    """
    Generate deterministic static reference data for the factory model.

    Returns dicts for work_centers, production_lines, suppliers, materials,
    routings (WorkCenter→WorkCenter), line_assignments, and material_suppliers.
    """
    rng = _rng(seed)

    # --- Work Centers --------------------------------------------------------
    work_centers = []
    for i in range(config.SIM_WORK_CENTER_COUNT):
        wc_type = WORK_CENTER_TYPES[i % len(WORK_CENTER_TYPES)]
        work_centers.append({
            "id": f"WC-{i+1:03d}",
            "name": f"{wc_type} Center {i+1}",
            "type": wc_type,
            "department": DEPARTMENTS[i % len(DEPARTMENTS)],
            "capacity_units_per_hour": int(rng.integers(5, 50)),
            "setup_time_min": int(rng.integers(10, 120)),
        })

    # --- Production Lines & Routings ----------------------------------------
    # Each line uses an ordered subset of 4–7 work centers as its routing.
    production_lines = []
    routings: list[dict[str, Any]] = []   # WorkCenter→WorkCenter sequential edges
    line_assignments: list[dict[str, Any]] = []  # ProductionLine→WorkCenter

    wc_ids = [wc["id"] for wc in work_centers]

    for i in range(config.SIM_PRODUCTION_LINE_COUNT):
        line_id = f"PL-{i+1:02d}"
        product_family = PRODUCT_FAMILIES[i % len(PRODUCT_FAMILIES)]
        production_lines.append({"id": line_id, "name": f"Line {i+1}", "product_family": product_family})

        # Pick 4–7 distinct work centers for this line's routing
        n_steps = int(rng.integers(4, 8))
        chosen = rng.choice(wc_ids, size=min(n_steps, len(wc_ids)), replace=False).tolist()

        for seq, wc_id in enumerate(chosen):
            line_assignments.append({"line_id": line_id, "wc_id": wc_id, "sequence": seq})

        # Build ROUTES_TO edges along the sequence
        for j in range(len(chosen) - 1):
            pair = (chosen[j], chosen[j + 1])
            # Deduplicate
            if not any(r["from"] == pair[0] and r["to"] == pair[1] for r in routings):
                routings.append({"from": pair[0], "to": pair[1], "sequence": j})

    # --- Suppliers -----------------------------------------------------------
    suppliers = []
    for i in range(config.SIM_SUPPLIER_COUNT):
        # reliability_score 0.0–1.0; lower → higher avg delay
        rel = float(rng.uniform(0.5, 0.99))
        suppliers.append({
            "id": f"SUP-{i+1:03d}",
            "name": f"Supplier {i+1} ({SUPPLIER_CATEGORIES[i % len(SUPPLIER_CATEGORIES)]})",
            "category": SUPPLIER_CATEGORIES[i % len(SUPPLIER_CATEGORIES)],
            "reliability_score": round(rel, 3),
            "avg_lead_time_days": int(rng.integers(3, 30)),
        })

    # --- Materials -----------------------------------------------------------
    materials = []
    material_suppliers: list[dict[str, str]] = []
    sup_ids = [s["id"] for s in suppliers]

    for i in range(config.SIM_MATERIAL_COUNT):
        mat_type = MATERIAL_TYPES[i % len(MATERIAL_TYPES)]
        mat_id = f"MAT-{i+1:04d}"
        materials.append({
            "id": mat_id,
            "name": f"{mat_type} #{i+1}",
            "type": mat_type,
            "unit_of_measure": rng.choice(["EA", "KG", "M", "L", "PCE"]),
            "reorder_point": int(rng.integers(10, 500)),
            "safety_stock": int(rng.integers(5, 100)),
        })
        # Each material has 1–3 approved suppliers
        n_sups = int(rng.integers(1, 4))
        chosen_sups = rng.choice(sup_ids, size=min(n_sups, len(sup_ids)), replace=False)
        for sup_id in chosen_sups:
            material_suppliers.append({"mat_id": mat_id, "sup_id": sup_id})

    return {
        "work_centers": work_centers,
        "production_lines": production_lines,
        "routings": routings,
        "line_assignments": line_assignments,
        "suppliers": suppliers,
        "materials": materials,
        "material_suppliers": material_suppliers,
    }


# =============================================================================
# Neo4j Schema Bootstrap (idempotent)
# =============================================================================
SCHEMA_QUERIES: list[str] = [
    "CREATE CONSTRAINT IF NOT EXISTS FOR (wc:WorkCenter)     REQUIRE wc.id IS UNIQUE",
    "CREATE CONSTRAINT IF NOT EXISTS FOR (pl:ProductionLine) REQUIRE pl.id IS UNIQUE",
    "CREATE CONSTRAINT IF NOT EXISTS FOR (s:Supplier)        REQUIRE s.id IS UNIQUE",
    "CREATE CONSTRAINT IF NOT EXISTS FOR (m:Material)        REQUIRE m.id IS UNIQUE",
    "CREATE CONSTRAINT IF NOT EXISTS FOR (wo:WorkOrder)      REQUIRE wo.id IS UNIQUE",
    "CREATE CONSTRAINT IF NOT EXISTS FOR (po:PurchaseOrder)  REQUIRE po.id IS UNIQUE",
    "CREATE INDEX IF NOT EXISTS FOR (e:WorkOrderEvent) ON (e.work_center_id, e.timestamp)",
    "CREATE INDEX IF NOT EXISTS FOR (e:WorkOrderEvent) ON (e.timestamp)",
    "CREATE INDEX IF NOT EXISTS FOR (po:PurchaseOrder) ON (po.promised_date)",
]


async def ensure_schema(driver: AsyncGraphDatabase.driver) -> None:
    async with driver.session() as session:
        for q in SCHEMA_QUERIES:
            await session.run(q)
    log.info("Neo4j schema ensured")


# =============================================================================
# Cypher: static layer seed
# =============================================================================
async def seed_static_layer(
    driver: AsyncGraphDatabase.driver,
    data: dict[str, Any],
) -> None:
    """Write all static reference nodes and edges (idempotent MERGEs)."""
    async with driver.session() as session:

        # WorkCenters
        for wc in data["work_centers"]:
            await session.run(
                """
                MERGE (wc:WorkCenter {id: $id})
                  ON CREATE SET wc.name                   = $name,
                                wc.type                   = $type,
                                wc.department             = $department,
                                wc.capacity_units_per_hour= $capacity_units_per_hour,
                                wc.setup_time_min         = $setup_time_min
                  ON MATCH  SET wc.capacity_units_per_hour= $capacity_units_per_hour
                """,
                wc,
            )

        # ProductionLines
        for pl in data["production_lines"]:
            await session.run(
                """
                MERGE (pl:ProductionLine {id: $id})
                  ON CREATE SET pl.name = $name, pl.product_family = $product_family
                """,
                pl,
            )

        # ROUTES_TO edges
        for r in data["routings"]:
            await session.run(
                """
                MATCH (a:WorkCenter {id: $from})
                MATCH (b:WorkCenter {id: $to})
                MERGE (a)-[:ROUTES_TO {sequence: $sequence}]->(b)
                """,
                r,
            )

        # ProductionLine USES WorkCenter
        for la in data["line_assignments"]:
            await session.run(
                """
                MATCH (pl:ProductionLine {id: $line_id})
                MATCH (wc:WorkCenter     {id: $wc_id})
                MERGE (pl)-[:USES {sequence: $sequence}]->(wc)
                """,
                la,
            )

        # Suppliers
        for s in data["suppliers"]:
            await session.run(
                """
                MERGE (s:Supplier {id: $id})
                  ON CREATE SET s.name               = $name,
                                s.category           = $category,
                                s.reliability_score  = $reliability_score,
                                s.avg_lead_time_days = $avg_lead_time_days
                """,
                s,
            )

        # Materials
        for m in data["materials"]:
            await session.run(
                """
                MERGE (m:Material {id: $id})
                  ON CREATE SET m.name            = $name,
                                m.type            = $type,
                                m.unit_of_measure = $unit_of_measure,
                                m.reorder_point   = $reorder_point,
                                m.safety_stock    = $safety_stock
                """,
                m,
            )

        # Supplier SUPPLIES Material
        for ms in data["material_suppliers"]:
            await session.run(
                """
                MATCH (s:Supplier {id: $sup_id})
                MATCH (m:Material {id: $mat_id})
                MERGE (s)-[:SUPPLIES]->(m)
                """,
                ms,
            )

    log.info(
        "Static layer seeded: %d work centers, %d lines, %d suppliers, %d materials",
        len(data["work_centers"]),
        len(data["production_lines"]),
        len(data["suppliers"]),
        len(data["materials"]),
    )


# =============================================================================
# Simulation helpers
# =============================================================================
def _po_delay_days(supplier: dict[str, Any], rng: np.random.Generator) -> float:
    """
    Draw a PO delivery delay (days) from a log-normal distribution.
    Lower reliability_score → heavier tail (more late deliveries).
    """
    sigma = 1.5 * (1.0 - supplier["reliability_score"])  # 0 for perfect, 0.75 for worst
    mu = 0.0
    raw = float(rng.lognormal(mean=mu, sigma=max(sigma, 0.01)))
    # Shift so that ~50% of POs from a reliable supplier arrive on time (delay <= 0).
    adjusted = raw - 1.0  # negative = early, positive = late
    return round(adjusted, 2)


def _production_delay_minutes(
    wc: dict[str, Any],
    event_type: str,
    po_delay_context: float,
    rng: np.random.Generator,
) -> float:
    """
    Simulate production delay at a work center.

    - STANDARD: small normally-distributed deviation from schedule
    - BREAKDOWN: large delay (machine downtime)
    - MATERIAL_SHORTAGE: delay proportional to the PO delay that triggered it
    - REWORK: medium delay for quality failures
    - SETUP_OVERAGE: moderate delay when setup takes longer than planned
    """
    base = {
        "STANDARD": float(rng.normal(5, 15)),
        "BREAKDOWN": float(rng.normal(120, 60)),
        "MATERIAL_SHORTAGE": po_delay_context * 60 + float(rng.normal(30, 20)),
        "REWORK": float(rng.normal(45, 20)),
        "SETUP_OVERAGE": float(rng.normal(wc["setup_time_min"] * 0.4, 10)),
    }[event_type]
    return round(max(base, 0.0), 1)


# =============================================================================
# Simulation cycle
# =============================================================================
async def simulation_cycle(
    driver: AsyncGraphDatabase.driver,
    static_data: dict[str, Any],
    rng: np.random.Generator,
) -> tuple[int, int]:
    """
    Generate one batch of work order events and purchase orders and persist
    them to Neo4j.

    Returns (events_written, pos_written).
    """
    now_ts = int(time.time())
    now_dt = datetime.fromtimestamp(now_ts, tz=timezone.utc)

    wc_list = static_data["work_centers"]
    sup_list = static_data["suppliers"]
    mat_list = static_data["materials"]
    mat_sup_map: dict[str, list[str]] = {}
    for ms in static_data["material_suppliers"]:
        mat_sup_map.setdefault(ms["mat_id"], []).append(ms["sup_id"])

    # Build supplier lookup
    sup_by_id = {s["id"]: s for s in sup_list}

    # Map each work center to a set of materials it might consume
    # (derived from routing position: first 2 work centers in any line need materials)
    wc_materials: dict[str, list[str]] = {wc["id"]: [] for wc in wc_list}
    for la in static_data["line_assignments"]:
        if la["sequence"] < 3:  # first 3 routing steps consume raw materials
            # Pick ~3 random materials for this work center
            mats = rng.choice([m["id"] for m in mat_list], size=3, replace=False).tolist()
            wc_materials[la["wc_id"]] = list(set(wc_materials[la["wc_id"]] + mats))

    # --- Determine which work centers have late PO exposure ------------------
    # Query recent POs that are late to inform event-type probability
    async with driver.session() as session:
        result = await session.run(
            """
            MATCH (po:PurchaseOrder)-[:PROCURES]->(m:Material)<-[:CONSUMES]-(:WorkOrder)
                  -[:HAS_EVENT]->(:WorkOrderEvent)-[:AT_WORK_CENTER]->(wc:WorkCenter)
            WHERE po.delay_days > 0
            WITH wc.id AS wc_id, avg(po.delay_days) AS avg_po_delay
            RETURN wc_id, avg_po_delay
            """
        )
        po_delay_by_wc: dict[str, float] = {
            r["wc_id"]: r["avg_po_delay"] async for r in result
        }

    # --- Generate Work Order Events ------------------------------------------
    n_wos = int(rng.poisson(config.SIM_WO_ARRIVAL_RATE))
    events_written = 0

    async with driver.session() as session:
        for _ in range(n_wos):
            wc = wc_list[int(rng.integers(len(wc_list)))]
            wc_id = wc["id"]

            # Event type probabilities influenced by procurement context
            po_delay_ctx = po_delay_by_wc.get(wc_id, 0.0)
            shortage_prob = min(0.3, po_delay_ctx / 10.0)  # caps at 30%
            breakdown_prob = config.SIM_BREAKDOWN_PROB

            roll = float(rng.uniform())
            if roll < breakdown_prob:
                event_type = "BREAKDOWN"
            elif roll < breakdown_prob + shortage_prob:
                event_type = "MATERIAL_SHORTAGE"
            elif roll < breakdown_prob + shortage_prob + 0.05:
                event_type = "REWORK"
            elif roll < breakdown_prob + shortage_prob + 0.10:
                event_type = "SETUP_OVERAGE"
            else:
                event_type = "STANDARD"

            delay_min = _production_delay_minutes(wc, event_type, po_delay_ctx, rng)
            utilization = round(float(rng.uniform(0.4, 1.0)), 3)

            # Work order (new or reuse recent)
            wo_id = f"WO-{uuid.uuid4().hex[:8].upper()}"
            product_id = f"PROD-{int(rng.integers(1, 20)):03d}"
            qty = int(rng.integers(1, 500))
            due_offset = int(rng.integers(1, 30))
            due_date = (now_dt + timedelta(days=due_offset)).isoformat()
            priority = str(rng.choice(PRIORITIES))

            # Upsert WorkOrder
            await session.run(
                """
                MERGE (wo:WorkOrder {id: $wo_id})
                  ON CREATE SET wo.product_id   = $product_id,
                                wo.quantity     = $qty,
                                wo.due_date     = $due_date,
                                wo.priority     = $priority,
                                wo.release_date = $release_date,
                                wo.status       = 'IN_PROGRESS'
                """,
                {
                    "wo_id": wo_id,
                    "product_id": product_id,
                    "qty": qty,
                    "due_date": due_date,
                    "priority": priority,
                    "release_date": now_dt.isoformat(),
                },
            )

            # Create WorkOrderEvent
            event_id = f"EVT-{uuid.uuid4().hex[:12].upper()}"
            await session.run(
                """
                MATCH (wo:WorkOrder {id: $wo_id})
                MATCH (wc:WorkCenter {id: $wc_id})

                CREATE (evt:WorkOrderEvent {
                    id:                $event_id,
                    timestamp:         $timestamp,
                    work_center_id:    $wc_id,
                    status:            $status,
                    delay_minutes:     $delay_minutes,
                    utilization:       $utilization,
                    setup_time_actual: $setup_time_actual,
                    run_time_actual:   $run_time_actual,
                    scrap_qty:         $scrap_qty,
                    event_type:        $event_type
                })
                CREATE (wo)-[:HAS_EVENT]->(evt)
                CREATE (evt)-[:AT_WORK_CENTER]->(wc)

                // Temporal chain: link to previous latest event at this work center
                WITH wo, evt, wc
                OPTIONAL MATCH (wo)-[:HAS_EVENT]->(prev:WorkOrderEvent)
                  WHERE prev.timestamp < evt.timestamp
                WITH evt, prev ORDER BY prev.timestamp DESC LIMIT 1
                FOREACH (_ IN CASE WHEN prev IS NOT NULL THEN [1] ELSE [] END |
                    CREATE (prev)-[:NEXT]->(evt)
                )
                """,
                {
                    "wo_id": wo_id,
                    "wc_id": wc_id,
                    "event_id": event_id,
                    "timestamp": now_ts,
                    "status": "IN_PROGRESS" if event_type != "BREAKDOWN" else "ON_HOLD",
                    "delay_minutes": delay_min,
                    "utilization": utilization,
                    "setup_time_actual": int(rng.integers(
                        wc["setup_time_min"], wc["setup_time_min"] * 2
                    )),
                    "run_time_actual": int(rng.integers(10, 480)),
                    "scrap_qty": int(rng.integers(0, max(1, qty // 20))),
                    "event_type": event_type,
                },
            )

            # Attach material consumption links to WorkOrder
            consumed_mats = wc_materials.get(wc_id, [])
            for mat_id in consumed_mats[:2]:  # consume up to 2 materials
                await session.run(
                    """
                    MATCH (wo:WorkOrder {id: $wo_id})
                    MATCH (m:Material   {id: $mat_id})
                    MERGE (wo)-[:CONSUMES]->(m)
                    """,
                    {"wo_id": wo_id, "mat_id": mat_id},
                )

            events_written += 1

    # --- Generate Purchase Orders -------------------------------------------
    # Emit ~2 POs per cycle on average
    n_pos = int(rng.poisson(2.0))
    pos_written = 0

    async with driver.session() as session:
        for _ in range(n_pos):
            mat = mat_list[int(rng.integers(len(mat_list)))]
            sup_candidates = mat_sup_map.get(mat["id"], [])
            if not sup_candidates:
                continue
            sup_id = str(rng.choice(sup_candidates))
            supplier = sup_by_id[sup_id]

            lead_days = supplier["avg_lead_time_days"]
            delay_days = _po_delay_days(supplier, rng)
            promised_date = (now_dt + timedelta(days=lead_days)).isoformat()
            actual_date = (now_dt + timedelta(days=lead_days + delay_days)).isoformat()
            po_status = "DELIVERED" if delay_days <= 0 else (
                "LATE" if delay_days > 2 else "AT_RISK"
            )

            po_id = f"PO-{uuid.uuid4().hex[:10].upper()}"
            await session.run(
                """
                MATCH (s:Supplier {id: $sup_id})
                MATCH (m:Material  {id: $mat_id})

                CREATE (po:PurchaseOrder {
                    id:             $po_id,
                    promised_date:  $promised_date,
                    actual_date:    $actual_date,
                    delay_days:     $delay_days,
                    quantity:       $quantity,
                    status:         $status,
                    unit_price:     $unit_price,
                    created_at:     $created_at
                })
                CREATE (po)-[:FROM]->(s)
                CREATE (po)-[:PROCURES]->(m)
                """,
                {
                    "sup_id": sup_id,
                    "mat_id": mat["id"],
                    "po_id": po_id,
                    "promised_date": promised_date,
                    "actual_date": actual_date,
                    "delay_days": round(delay_days, 2),
                    "quantity": int(rng.integers(50, 2000)),
                    "status": po_status,
                    "unit_price": round(float(rng.uniform(1.0, 500.0)), 2),
                    "created_at": now_dt.isoformat(),
                },
            )
            pos_written += 1

    return events_written, pos_written


# =============================================================================
# Main loop
# =============================================================================
async def main(*, seed_only: bool = False, once: bool = False) -> None:
    log.info("Connecting to Neo4j at %s ...", config.NEO4J_URI)
    driver = AsyncGraphDatabase.driver(
        config.NEO4J_URI,
        auth=(config.NEO4J_USER, config.NEO4J_PASSWORD),
    )

    try:
        async with driver.session() as s:
            result = await s.run("RETURN 1 AS ping")
            await result.consume()
        log.info("Neo4j connection verified")

        await ensure_schema(driver)

        static_data = build_static_data(config.SIM_SEED)
        await seed_static_layer(driver, static_data)

        if seed_only:
            log.info("--seed-only: static layer bootstrapped.  Exiting.")
            return

        # Use a seeded RNG for reproducible streams; advance it each cycle.
        rng = _rng(config.SIM_SEED + 1000)

        if once:
            events, pos = await simulation_cycle(driver, static_data, rng)
            log.info("Single cycle: %d events, %d POs written", events, pos)
            return

        log.info(
            "Starting continuous simulation (every %ds).  Ctrl-C to stop.",
            config.SIM_INTERVAL_S,
        )
        while not _shutdown.is_set():
            t0 = time.monotonic()
            try:
                events, pos = await simulation_cycle(driver, static_data, rng)
                elapsed = time.monotonic() - t0
                log.info(
                    "Cycle OK  |  events=%d  pos=%d  |  %.2fs",
                    events, pos, elapsed,
                )
            except Exception:
                log.exception("Unexpected error during simulation cycle")

            try:
                await asyncio.wait_for(
                    _shutdown.wait(), timeout=config.SIM_INTERVAL_S
                )
            except asyncio.TimeoutError:
                pass

    finally:
        await driver.close()
        log.info("Neo4j driver closed.  Exiting.")


# =============================================================================
# Entry
# =============================================================================
if __name__ == "__main__":
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, _handle_signal)

    seed_only_mode = "--seed-only" in sys.argv
    once_mode = "--once" in sys.argv
    asyncio.run(main(seed_only=seed_only_mode, once=once_mode))
