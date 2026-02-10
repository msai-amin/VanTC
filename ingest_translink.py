#!/usr/bin/env python3
"""
VanTC -- TransLink GTFS-Realtime Ingestion Pipeline
====================================================
Asynchronous poller that fetches VehiclePositions and TripUpdates from the
TransLink GTFS-RT v3 API, parses the Protocol Buffer payloads, and writes
them into Neo4j as an append-only temporal graph.

Graph Schema (dynamic layer):
    (:Vehicle {vehicle_id, label})
    (:Observation {timestamp, lat, lon, speed, delay_s, trip_id, route_id,
                   stop_id, stop_sequence, congestion_level, current_status})
    (:Vehicle)-[:OBSERVED]->(:Observation)
    (:Observation)-[:NEXT]->(:Observation)          # temporal chain
    (:Observation)-[:AT_STOP]->(:Stop)              # spatial anchor

Static (:Stop) and (:Route) nodes are created via MERGE so the graph
bootstraps itself from the real-time feed on first run.

Usage:
    python ingest_translink.py          # runs forever; Ctrl-C to stop
    python ingest_translink.py --once   # single poll then exit (testing)
"""

from __future__ import annotations

import asyncio
import logging
import signal
import sys
import time
from datetime import datetime, timezone
from typing import Any

import aiohttp
from google.transit import gtfs_realtime_pb2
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
log = logging.getLogger("vantc.ingest")

# =============================================================================
# Graceful shutdown flag
# =============================================================================
_shutdown = asyncio.Event()


def _handle_signal(sig: int, _frame: Any) -> None:
    log.info("Received signal %s -- initiating graceful shutdown", signal.Signals(sig).name)
    _shutdown.set()


# =============================================================================
# GTFS-RT Fetch
# =============================================================================
async def fetch_feed(session: aiohttp.ClientSession, url: str) -> gtfs_realtime_pb2.FeedMessage:
    """Download a GTFS-RT feed and parse the protobuf payload."""
    feed = gtfs_realtime_pb2.FeedMessage()
    async with session.get(url, timeout=aiohttp.ClientTimeout(total=20)) as resp:
        resp.raise_for_status()
        data = await resp.read()
        feed.ParseFromString(data)
    return feed


# =============================================================================
# Neo4j Schema Bootstrap (idempotent)
# =============================================================================
SCHEMA_QUERIES: list[str] = [
    # Constraints ensure uniqueness and act as implicit indexes.
    "CREATE CONSTRAINT IF NOT EXISTS FOR (s:Stop) REQUIRE s.stop_id IS UNIQUE",
    "CREATE CONSTRAINT IF NOT EXISTS FOR (r:Route) REQUIRE r.route_id IS UNIQUE",
    "CREATE CONSTRAINT IF NOT EXISTS FOR (v:Vehicle) REQUIRE v.vehicle_id IS UNIQUE",
    # Composite index for fast temporal chain lookups.
    "CREATE INDEX IF NOT EXISTS FOR (o:Observation) ON (o.vehicle_id, o.timestamp)",
    # Index for time-range scans during training data extraction.
    "CREATE INDEX IF NOT EXISTS FOR (o:Observation) ON (o.timestamp)",
]


async def ensure_schema(driver: AsyncGraphDatabase.driver) -> None:
    """Create constraints and indexes if they don't already exist."""
    async with driver.session() as session:
        for q in SCHEMA_QUERIES:
            await session.run(q)
    log.info("Neo4j schema constraints and indexes ensured")


# =============================================================================
# Cypher Templates
# =============================================================================
# We use MERGE for Vehicles, Stops, and Routes (idempotent upserts) and
# CREATE for Observations (append-only; each poll produces new nodes).
# The temporal chain is maintained by linking the new Observation to the
# previous latest Observation for the same vehicle.

UPSERT_VEHICLE_AND_OBSERVATION = """\
// --- 1. Merge the Vehicle node -----------------------------------------------
MERGE (v:Vehicle {vehicle_id: $vehicle_id})
  ON CREATE SET v.label = $label
  ON MATCH  SET v.label = coalesce($label, v.label)

// --- 2. Create the immutable Observation node --------------------------------
CREATE (obs:Observation {
    vehicle_id:       $vehicle_id,
    timestamp:        $timestamp,
    lat:              $lat,
    lon:              $lon,
    speed:            $speed,
    delay_s:          $delay_s,
    trip_id:          $trip_id,
    route_id:         $route_id,
    stop_id:          $stop_id,
    stop_sequence:    $stop_sequence,
    congestion_level: $congestion_level,
    current_status:   $current_status
})

// --- 3. Link Vehicle -> Observation ------------------------------------------
CREATE (v)-[:OBSERVED]->(obs)

// --- 4. Temporal chain: find the previous latest Observation for this vehicle
//     and link it to the new one.  The subquery avoids locking issues. --------
WITH v, obs
OPTIONAL MATCH (v)-[:OBSERVED]->(prev:Observation)
  WHERE prev.timestamp < obs.timestamp
WITH obs, prev
  ORDER BY prev.timestamp DESC
  LIMIT 1
FOREACH (_ IN CASE WHEN prev IS NOT NULL THEN [1] ELSE [] END |
    CREATE (prev)-[:NEXT]->(obs)
)

// --- 5. Spatial anchor: link Observation -> Stop (if stop_id is known) -------
WITH obs
OPTIONAL MATCH (s:Stop {stop_id: obs.stop_id})
FOREACH (_ IN CASE WHEN s IS NOT NULL THEN [1] ELSE [] END |
    CREATE (obs)-[:AT_STOP]->(s)
)
"""

MERGE_STOP = """\
MERGE (s:Stop {stop_id: $stop_id})
  ON CREATE SET s.name = $name, s.lat = $lat, s.lon = $lon
  ON MATCH  SET s.lat = coalesce($lat, s.lat),
               s.lon = coalesce($lon, s.lon)
"""

MERGE_ROUTE = """\
MERGE (r:Route {route_id: $route_id})
  ON CREATE SET r.short_name = $short_name
"""

MERGE_ROUTE_SERVES_STOP = """\
MATCH (r:Route {route_id: $route_id})
MATCH (s:Stop  {stop_id:  $stop_id})
MERGE (r)-[:SERVES {stop_sequence: $stop_sequence}]->(s)
"""

MERGE_STOP_CONNECTIVITY = """\
MATCH (s1:Stop {stop_id: $from_stop_id})
MATCH (s2:Stop {stop_id: $to_stop_id})
MERGE (s1)-[:CONNECTED_TO]->(s2)
"""


# =============================================================================
# Processing logic
# =============================================================================
async def process_positions(
    driver: AsyncGraphDatabase.driver,
    feed: gtfs_realtime_pb2.FeedMessage,
) -> int:
    """Parse VehiclePositions feed and write observations to Neo4j."""
    count = 0
    async with driver.session() as session:
        for entity in feed.entity:
            vp = entity.vehicle
            if not vp.HasField("position"):
                continue

            vehicle_id = vp.vehicle.id or vp.vehicle.label or entity.id
            ts = vp.timestamp if vp.timestamp else int(time.time())

            params: dict[str, Any] = {
                "vehicle_id": str(vehicle_id),
                "label": vp.vehicle.label or str(vehicle_id),
                "timestamp": ts,
                "lat": vp.position.latitude,
                "lon": vp.position.longitude,
                "speed": vp.position.speed if vp.position.HasField("speed") else None,
                "delay_s": None,            # filled from TripUpdates
                "trip_id": vp.trip.trip_id if vp.HasField("trip") else None,
                "route_id": vp.trip.route_id if vp.HasField("trip") else None,
                "stop_id": vp.stop_id if vp.HasField("stop_id") else None,
                "stop_sequence": vp.current_stop_sequence if vp.HasField("current_stop_sequence") else None,
                "congestion_level": vp.congestion_level if vp.HasField("congestion_level") else None,
                "current_status": vp.current_status if vp.HasField("current_status") else None,
            }

            await session.run(UPSERT_VEHICLE_AND_OBSERVATION, params)
            count += 1

            # Bootstrap Stop node from position data if a stop_id is present.
            if params["stop_id"]:
                await session.run(
                    MERGE_STOP,
                    {"stop_id": params["stop_id"], "name": None, "lat": None, "lon": None},
                )

    return count


async def process_trip_updates(
    driver: AsyncGraphDatabase.driver,
    feed: gtfs_realtime_pb2.FeedMessage,
) -> int:
    """
    Parse TripUpdates feed.  For each StopTimeUpdate we:
      - MERGE the Stop + Route nodes.
      - Build stop-to-stop connectivity edges along the trip.
      - Update delay_s on the latest Observation for the vehicle (if exists).
    """
    count = 0
    async with driver.session() as session:
        for entity in feed.entity:
            tu = entity.trip_update
            trip_id = tu.trip.trip_id if tu.HasField("trip") else None
            route_id = tu.trip.route_id if tu.HasField("trip") else None
            vehicle_id = tu.vehicle.id if tu.HasField("vehicle") else None

            if route_id:
                await session.run(
                    MERGE_ROUTE,
                    {"route_id": route_id, "short_name": route_id},
                )

            prev_stop_id: str | None = None

            for stu in tu.stop_time_update:
                stop_id = stu.stop_id
                delay = None
                if stu.HasField("arrival") and stu.arrival.HasField("delay"):
                    delay = stu.arrival.delay
                elif stu.HasField("departure") and stu.departure.HasField("delay"):
                    delay = stu.departure.delay

                seq = stu.stop_sequence if stu.HasField("stop_sequence") else None

                # Merge Stop
                await session.run(
                    MERGE_STOP,
                    {"stop_id": stop_id, "name": None, "lat": None, "lon": None},
                )

                # Route -> Stop relationship
                if route_id and seq is not None:
                    await session.run(
                        MERGE_ROUTE_SERVES_STOP,
                        {"route_id": route_id, "stop_id": stop_id, "stop_sequence": seq},
                    )

                # Stop connectivity along the trip
                if prev_stop_id and prev_stop_id != stop_id:
                    await session.run(
                        MERGE_STOP_CONNECTIVITY,
                        {"from_stop_id": prev_stop_id, "to_stop_id": stop_id},
                    )
                prev_stop_id = stop_id

                # Stamp delay onto the most recent Observation for this vehicle.
                if vehicle_id and delay is not None:
                    await session.run(
                        """
                        MATCH (v:Vehicle {vehicle_id: $vid})-[:OBSERVED]->(obs:Observation)
                        WHERE obs.stop_id = $stop_id OR obs.stop_id IS NULL
                        WITH obs ORDER BY obs.timestamp DESC LIMIT 1
                        SET obs.delay_s = $delay
                        """,
                        {"vid": str(vehicle_id), "stop_id": stop_id, "delay": delay},
                    )

                count += 1

    return count


# =============================================================================
# Main loop
# =============================================================================
async def poll_cycle(
    session: aiohttp.ClientSession,
    driver: AsyncGraphDatabase.driver,
) -> None:
    """Execute one poll-parse-write cycle for both feeds."""
    t0 = time.monotonic()

    # Fetch both feeds concurrently.
    pos_feed, trip_feed = await asyncio.gather(
        fetch_feed(session, config.TRANSLINK_POSITIONS_URL),
        fetch_feed(session, config.TRANSLINK_TRIP_UPDATES_URL),
    )

    ts_header = datetime.fromtimestamp(
        pos_feed.header.timestamp, tz=timezone.utc
    ).isoformat() if pos_feed.header.timestamp else "unknown"

    # Write to Neo4j concurrently.
    pos_count, trip_count = await asyncio.gather(
        process_positions(driver, pos_feed),
        process_trip_updates(driver, trip_feed),
    )

    elapsed = time.monotonic() - t0
    log.info(
        "Poll OK  |  feed_ts=%s  |  positions=%d  trip_updates=%d  |  %.2fs",
        ts_header,
        pos_count,
        trip_count,
        elapsed,
    )


async def main(*, once: bool = False) -> None:
    """Entry point: connect to Neo4j, poll TransLink in a loop."""
    if not config.TRANSLINK_API_KEY:
        log.error("TRANSLINK_API_KEY is not set.  See .env.example.")
        sys.exit(1)

    log.info("Connecting to Neo4j at %s ...", config.NEO4J_URI)
    driver = AsyncGraphDatabase.driver(
        config.NEO4J_URI,
        auth=(config.NEO4J_USER, config.NEO4J_PASSWORD),
    )

    try:
        # Verify connectivity.
        async with driver.session() as s:
            result = await s.run("RETURN 1 AS ping")
            await result.consume()
        log.info("Neo4j connection verified")

        await ensure_schema(driver)

        async with aiohttp.ClientSession() as http_session:
            if once:
                await poll_cycle(http_session, driver)
                return

            log.info(
                "Starting continuous polling (every %ds).  Press Ctrl-C to stop.",
                config.POLL_INTERVAL_S,
            )
            while not _shutdown.is_set():
                try:
                    await poll_cycle(http_session, driver)
                except aiohttp.ClientError as exc:
                    log.warning("HTTP error during poll: %s", exc)
                except Exception:
                    log.exception("Unexpected error during poll cycle")

                # Wait for the next cycle or until shutdown is signalled.
                try:
                    await asyncio.wait_for(
                        _shutdown.wait(), timeout=config.POLL_INTERVAL_S
                    )
                except asyncio.TimeoutError:
                    pass  # Normal: timeout means it's time to poll again.

    finally:
        await driver.close()
        log.info("Neo4j driver closed.  Exiting.")


# =============================================================================
# Entry
# =============================================================================
if __name__ == "__main__":
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, _handle_signal)

    once_mode = "--once" in sys.argv
    asyncio.run(main(once=once_mode))
