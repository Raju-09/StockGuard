"""
src/audit.py — Persistent Decision Audit Ledger & Purchase Order Tracker.

Every inventory recommendation, human override, and purchase order approval
is recorded in an SQLite database (data/audit_log.db).

Provides:
1. Traceable decision IDs (SG-YYYYMMDD-XXXX).
2. Human-in-the-loop action logging (APPROVED, ADJUSTED, DISMISSED).
3. Purchase Order status lifecycle (DRAFT -> APPROVED -> IN_TRANSIT -> RECEIVED).
4. Immutable historical query endpoints for compliance and accuracy post-mortems.
"""

from __future__ import annotations

import sqlite3
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

DB_PATH = Path(__file__).resolve().parents[1] / "data" / "audit_log.db"


def get_db_connection(db_path: Path | str = DB_PATH) -> sqlite3.Connection:
    """Connect to SQLite database and ensure tables exist."""
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path))
    conn.row_factory = sqlite3.Row
    _init_schema(conn)
    return conn


def _init_schema(conn: sqlite3.Connection) -> None:
    """Initialize audit tables if not existing."""
    with conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS decisions (
                decision_id TEXT PRIMARY KEY,
                created_at TEXT NOT NULL,
                sku TEXT NOT NULL,
                forecast_p50 REAL NOT NULL,
                forecast_p90 REAL NOT NULL,
                inventory_position INTEGER NOT NULL,
                recommended_order INTEGER NOT NULL,
                action_status TEXT NOT NULL,  -- PENDING, APPROVED, ADJUSTED, DISMISSED
                approved_order INTEGER,
                reason TEXT,
                model_used TEXT,
                user_notes TEXT,
                retailer_id INTEGER NOT NULL DEFAULT 1
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS purchase_orders (
                po_number TEXT PRIMARY KEY,
                created_at TEXT NOT NULL,
                sku TEXT NOT NULL,
                ordered_units INTEGER NOT NULL,
                supplier TEXT,
                status TEXT NOT NULL,         -- DRAFT, APPROVED, IN_TRANSIT, RECEIVED
                unit_price REAL,
                total_cost REAL,
                expected_delivery_date TEXT,
                retailer_id INTEGER NOT NULL DEFAULT 1
            )
        """)
        for tbl in ("decisions", "purchase_orders"):
            cols = {r[1] for r in conn.execute(f"PRAGMA table_info({tbl})").fetchall()}
            if "retailer_id" not in cols:
                conn.execute(f"ALTER TABLE {tbl} ADD COLUMN retailer_id INTEGER NOT NULL DEFAULT 1")


def log_recommendation(
    *,
    sku: str,
    forecast_p50: float,
    forecast_p90: float,
    inventory_position: int,
    recommended_order: int,
    reason: str,
    model_used: str = "censoring_aware_v2.1",
    retailer_id: int = 1,
    db_path: Path | str = DB_PATH,
) -> str:
    """Log an initial recommendation and return a traceable decision ID.
    If a PENDING recommendation for this SKU already exists today, update it instead of creating duplicates.
    """
    conn = get_db_connection(db_path)
    try:
        with conn:
            today_prefix = datetime.utcnow().strftime("%Y-%m-%d")
            cursor = conn.execute(
                """
                SELECT decision_id FROM decisions
                WHERE sku = ? AND retailer_id = ? AND action_status = 'PENDING' AND created_at LIKE ?
                ORDER BY created_at DESC LIMIT 1
                """,
                (sku, retailer_id, f"{today_prefix}%"),
            )
            existing = cursor.fetchone()
            if existing:
                decision_id = existing["decision_id"]
                conn.execute(
                    """
                    UPDATE decisions
                    SET forecast_p50 = ?, forecast_p90 = ?, inventory_position = ?,
                        recommended_order = ?, approved_order = ?, reason = ?, model_used = ?
                    WHERE decision_id = ?
                    """,
                    (
                        forecast_p50,
                        forecast_p90,
                        inventory_position,
                        recommended_order,
                        recommended_order,
                        reason,
                        model_used,
                        decision_id,
                    ),
                )
                return decision_id

            decision_id = f"SG-{datetime.utcnow().strftime('%Y%m%d')}-{uuid.uuid4().hex[:6].upper()}"
            conn.execute(
                """
                INSERT INTO decisions (
                    decision_id, created_at, sku, forecast_p50, forecast_p90,
                    inventory_position, recommended_order, action_status, approved_order,
                    reason, model_used, user_notes, retailer_id
                ) VALUES (?, ?, ?, ?, ?, ?, ?, 'PENDING', ?, ?, ?, '', ?)
                """,
                (
                    decision_id,
                    datetime.utcnow().isoformat(),
                    sku,
                    forecast_p50,
                    forecast_p90,
                    inventory_position,
                    recommended_order,
                    recommended_order,
                    reason,
                    model_used,
                    retailer_id,
                ),
            )
            return decision_id
    finally:
        conn.close()


def record_action(
    *,
    decision_id: str,
    action: str,  # APPROVED, ADJUSTED, DISMISSED
    approved_units: int | None = None,
    user_notes: str = "",
    unit_price: float = 50.0,
    retailer_id: int = 1,
    db_path: Path | str = DB_PATH,
) -> dict[str, Any]:
    """Record human approval, adjustment, or dismissal of a recommendation."""
    conn = get_db_connection(db_path)
    with conn:
        cursor = conn.execute(
            "SELECT * FROM decisions WHERE decision_id = ? AND retailer_id = ?",
            (decision_id, retailer_id),
        )
        row = cursor.fetchone()
        if not row:
            conn.close()
            raise ValueError(f"Decision ID '{decision_id}' not found.")

        sku = row["sku"]
        final_units = approved_units if approved_units is not None else row["recommended_order"]

        conn.execute(
            """
            UPDATE decisions
            SET action_status = ?, approved_order = ?, user_notes = ?
            WHERE decision_id = ?
            """,
            (action, final_units, user_notes, decision_id),
        )

        po_number = None
        if action in ("APPROVED", "ADJUSTED") and final_units > 0:
            po_number = f"PO-{datetime.utcnow().strftime('%Y%m%d')}-{uuid.uuid4().hex[:4].upper()}"
            total_cost = round(final_units * unit_price, 2)
            conn.execute(
                """
                INSERT INTO purchase_orders (
                    po_number, created_at, sku, ordered_units, supplier, status,
                    unit_price, total_cost, expected_delivery_date, retailer_id
                ) VALUES (?, ?, ?, ?, 'Primary Supplier', 'APPROVED', ?, ?, '', ?)
                """,
                (
                    po_number,
                    datetime.utcnow().isoformat(),
                    sku,
                    final_units,
                    unit_price,
                    total_cost,
                    retailer_id,
                ),
            )

    conn.close()
    return {
        "decision_id": decision_id,
        "sku": sku,
        "action": action,
        "approved_units": final_units,
        "po_number": po_number,
        "status": "success",
    }


def get_audit_history(
    limit: int = 50,
    retailer_id: int = 1,
    db_path: Path | str = DB_PATH,
) -> list[dict[str, Any]]:
    """Query recent decisions and human approvals scoped to retailer_id."""
    conn = get_db_connection(db_path)
    cursor = conn.execute(
        "SELECT * FROM decisions WHERE retailer_id = ? ORDER BY created_at DESC LIMIT ?",
        (retailer_id, limit),
    )
    rows = [dict(r) for r in cursor.fetchall()]
    conn.close()
    return rows


def get_purchase_orders(
    limit: int = 50,
    retailer_id: int = 1,
    db_path: Path | str = DB_PATH,
) -> list[dict[str, Any]]:
    """Query created purchase orders scoped to retailer_id."""
    conn = get_db_connection(db_path)
    cursor = conn.execute(
        "SELECT * FROM purchase_orders WHERE retailer_id = ? ORDER BY created_at DESC LIMIT ?",
        (retailer_id, limit),
    )
    rows = [dict(r) for r in cursor.fetchall()]
    conn.close()
    return rows
