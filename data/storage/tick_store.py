import threading
from datetime import datetime, date
from pathlib import Path
from typing import Optional

import duckdb
import pandas as pd

from config.settings import DUCKDB_PATH


class TickStore:
    """
    Thread-safe DuckDB-backed store for:
    - Raw tick data
    - Resampled OHLCV bars (1m, 3m, 5m, 15m)
    - Computed features per bar
    """

    DDL = """
    CREATE TABLE IF NOT EXISTS ticks (
        ts          TIMESTAMPTZ NOT NULL,
        symbol      VARCHAR     NOT NULL,
        token       BIGINT,
        ltp         DOUBLE,
        volume      BIGINT,
        bid         DOUBLE,
        ask         DOUBLE,
        oi          BIGINT,       -- open interest (F&O)
        bid_qty     BIGINT,
        ask_qty     BIGINT,
        PRIMARY KEY (ts, symbol)
    );

    CREATE TABLE IF NOT EXISTS ohlcv (
        ts          TIMESTAMPTZ NOT NULL,
        symbol      VARCHAR     NOT NULL,
        timeframe   VARCHAR     NOT NULL,   -- '1m', '3m', '5m', '15m'
        open        DOUBLE,
        high        DOUBLE,
        low         DOUBLE,
        close       DOUBLE,
        volume      BIGINT,
        oi          BIGINT,
        vwap        DOUBLE,
        PRIMARY KEY (ts, symbol, timeframe)
    );

    CREATE TABLE IF NOT EXISTS agent_decisions (
        ts          TIMESTAMPTZ NOT NULL,
        symbol      VARCHAR,
        action      VARCHAR,        -- BUY / SELL / HOLD / SQUARE_OFF
        conviction  DOUBLE,         -- 0.0 – 1.0
        size_lots   INTEGER,
        reasoning   TEXT,
        signals_json TEXT,
        PRIMARY KEY (ts, symbol)
    );
    """

    def __init__(self, db_path: str = DUCKDB_PATH):
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = duckdb.connect(db_path)
        self._conn.execute(self.DDL)

    # ── Writes ──────────────────────────────────────────────────────────────

    def insert_tick(self, tick: dict) -> None:
        with self._lock:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO ticks
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    tick.get("ts", datetime.utcnow()),
                    tick["symbol"],
                    tick.get("token"),
                    tick.get("ltp"),
                    tick.get("volume", 0),
                    tick.get("bid"),
                    tick.get("ask"),
                    tick.get("oi", 0),
                    tick.get("bid_qty", 0),
                    tick.get("ask_qty", 0),
                ],
            )

    def insert_ticks_bulk(self, ticks: list[dict]) -> None:
        if not ticks:
            return
        df = pd.DataFrame(ticks)
        with self._lock:
            self._conn.execute("INSERT OR REPLACE INTO ticks SELECT * FROM df")

    def upsert_ohlcv(self, rows: list[dict]) -> None:
        if not rows:
            return
        df = pd.DataFrame(rows)
        with self._lock:
            self._conn.execute(
                "INSERT OR REPLACE INTO ohlcv SELECT * FROM df"
            )

    def log_decision(self, decision: dict) -> None:
        import json
        with self._lock:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO agent_decisions
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    decision.get("ts", datetime.utcnow()),
                    decision.get("symbol"),
                    decision.get("action"),
                    decision.get("conviction", 0.0),
                    decision.get("size_lots", 0),
                    decision.get("reasoning", ""),
                    json.dumps(decision.get("signals", {})),
                ],
            )

    # ── Reads ───────────────────────────────────────────────────────────────

    def get_ohlcv(
        self,
        symbol: str,
        timeframe: str = "5m",
        session_date: Optional[date] = None,
        limit: int = 100,
    ) -> pd.DataFrame:
        session_date = session_date or date.today()
        with self._lock:
            return self._conn.execute(
                """
                SELECT * FROM ohlcv
                WHERE symbol = ?
                  AND timeframe = ?
                  AND ts::DATE = ?
                ORDER BY ts DESC
                LIMIT ?
                """,
                [symbol, timeframe, session_date.isoformat(), limit],
            ).df()

    def get_ticks(
        self,
        symbol: str,
        session_date: Optional[date] = None,
        limit: int = 500,
    ) -> pd.DataFrame:
        session_date = session_date or date.today()
        with self._lock:
            return self._conn.execute(
                """
                SELECT * FROM ticks
                WHERE symbol = ?
                  AND ts::DATE = ?
                ORDER BY ts DESC
                LIMIT ?
                """,
                [symbol, session_date.isoformat(), limit],
            ).df()

    def get_vwap(self, symbol: str, session_date: Optional[date] = None) -> float:
        """Session VWAP from tick data."""
        session_date = session_date or date.today()
        with self._lock:
            result = self._conn.execute(
                """
                SELECT SUM(ltp * volume) / NULLIF(SUM(volume), 0) AS vwap
                FROM ticks
                WHERE symbol = ? AND ts::DATE = ?
                """,
                [symbol, session_date.isoformat()],
            ).fetchone()
        return result[0] if result and result[0] else 0.0

    def get_decisions_today(self) -> pd.DataFrame:
        with self._lock:
            return self._conn.execute(
                """
                SELECT * FROM agent_decisions
                WHERE ts::DATE = CURRENT_DATE
                ORDER BY ts DESC
                """,
            ).df()

    def close(self):
        self._conn.close()
