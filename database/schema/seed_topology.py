"""Seed static metadata tables in Supabase/Postgres from team_data_v2.

Loads:
- 120 verified servers from topology_verified_racks_only.csv -> servers_meta
- 6 CRAC unit IDs (cdz1..cdz6, NULL coords)                  -> cooling_units_meta
- Chiller unit ID ('chiller_active')                         -> chiller_units_meta

Safe to run multiple times (idempotent UPSERT).
"""

from __future__ import annotations

import csv
import os
from pathlib import Path

import psycopg
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_TOPOLOGY_CSV = (
    BASE_DIR.parent
    / "team_data_v2"
    / "04_for_Aya_IoT_Pipeline"
    / "topology_verified_racks_only.csv"
)

CRAC_UNITS = [
    (f"cdz{i}", None, None, None, "Unit ID only; raw Marconi100 has no verified floor coordinates.")
    for i in range(1, 7)
]

CHILLER_UNITS = [
    ("chiller_active", "Active chiller plant aggregate from Schneider telemetry."),
]


def main() -> None:
    load_dotenv(BASE_DIR / ".env")
    database_url = os.getenv("DATABASE_URL")
    if not database_url:
        raise RuntimeError("Missing DATABASE_URL in environment or .env file.")

    csv_path = Path(os.getenv("TOPOLOGY_CSV", str(DEFAULT_TOPOLOGY_CSV)))
    if not csv_path.exists():
        raise FileNotFoundError(f"Topology CSV not found: {csv_path}")

    server_rows = []
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            server_rows.append(
                (
                    int(row["server_id"]),
                    int(row["rack_id"]),
                    int(row["z_slot"]),
                    int(row["grid_x"]),
                    int(row["grid_y"]),
                    row.get("role") or None,
                    int(row["num_cpus"]) if row.get("num_cpus") else None,
                    int(row["num_gpus"]) if row.get("num_gpus") else None,
                    float(row["ram_gb"]) if row.get("ram_gb") else None,
                    float(row["rated_idle_w"]) if row.get("rated_idle_w") else None,
                    float(row["rated_max_w"]) if row.get("rated_max_w") else None,
                    float(row["z_norm"]) if row.get("z_norm") else None,
                    row.get("geometry_source") or None,
                )
            )

    with psycopg.connect(database_url) as conn:
        with conn.cursor() as cur:
            cur.executemany(
                """
                INSERT INTO servers_meta (
                    server_id, rack_id, z_slot, grid_x, grid_y,
                    role, num_cpus, num_gpus, ram_gb,
                    rated_idle_w, rated_max_w, z_norm, geometry_source
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (server_id) DO UPDATE SET
                    rack_id = EXCLUDED.rack_id,
                    z_slot = EXCLUDED.z_slot,
                    grid_x = EXCLUDED.grid_x,
                    grid_y = EXCLUDED.grid_y,
                    role = EXCLUDED.role,
                    num_cpus = EXCLUDED.num_cpus,
                    num_gpus = EXCLUDED.num_gpus,
                    ram_gb = EXCLUDED.ram_gb,
                    rated_idle_w = EXCLUDED.rated_idle_w,
                    rated_max_w = EXCLUDED.rated_max_w,
                    z_norm = EXCLUDED.z_norm,
                    geometry_source = EXCLUDED.geometry_source;
                """,
                server_rows,
            )

            cur.executemany(
                """
                INSERT INTO cooling_units_meta (unit_id, x_m, y_m, z_m, notes)
                VALUES (%s, %s, %s, %s, %s)
                ON CONFLICT (unit_id) DO UPDATE SET
                    notes = EXCLUDED.notes;
                """,
                CRAC_UNITS,
            )

            cur.executemany(
                """
                INSERT INTO chiller_units_meta (unit_id, notes)
                VALUES (%s, %s)
                ON CONFLICT (unit_id) DO UPDATE SET
                    notes = EXCLUDED.notes;
                """,
                CHILLER_UNITS,
            )
        conn.commit()

    print(f"Seeded {len(server_rows)} servers into servers_meta.")
    print(f"Seeded {len(CRAC_UNITS)} cooling units into cooling_units_meta.")
    print(f"Seeded {len(CHILLER_UNITS)} chiller units into chiller_units_meta.")


if __name__ == "__main__":
    main()
