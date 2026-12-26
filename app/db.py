"""Lightweight SQLite storage for PromptSentinel scan and protected chat logs."""

import sqlite3
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DB_PATH = ROOT / "data" / "promptsentinel_logs.db"


class ScanDatabase:
    """Stores masked scan and output-guard records in SQLite."""

    def __init__(self, db_path: Path = DEFAULT_DB_PATH) -> None:
        self.db_path = db_path

    def _connect(self) -> sqlite3.Connection:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        return conn

    def init(self) -> None:
        """Create the scans table and add Stage 1 columns if upgrading an older DB."""
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS scans (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    prompt_masked TEXT NOT NULL,
                    verdict TEXT NOT NULL,
                    regex_score REAL NOT NULL,
                    regex_verdict TEXT NOT NULL,
                    tfidf_score REAL NOT NULL,
                    distilbert_score REAL NOT NULL,
                    reason TEXT NOT NULL,
                    llm_called INTEGER NOT NULL DEFAULT 0,
                    output_leak_caught INTEGER NOT NULL DEFAULT 0,
                    output_leak_types TEXT NOT NULL DEFAULT ''
                )
                """
            )
            existing_cols = {
                row["name"] for row in conn.execute("PRAGMA table_info(scans)").fetchall()
            }
            if "llm_called" not in existing_cols:
                conn.execute("ALTER TABLE scans ADD COLUMN llm_called INTEGER NOT NULL DEFAULT 0")
            if "output_leak_caught" not in existing_cols:
                conn.execute(
                    "ALTER TABLE scans ADD COLUMN output_leak_caught INTEGER NOT NULL DEFAULT 0"
                )
            if "output_leak_types" not in existing_cols:
                conn.execute(
                    "ALTER TABLE scans ADD COLUMN output_leak_types TEXT NOT NULL DEFAULT ''"
                )
            conn.commit()

    def record_scan(
        self,
        *,
        prompt_masked: str,
        verdict: str,
        regex_score: float,
        regex_verdict: str,
        tfidf_score: float,
        distilbert_score: float,
        reason: str,
        llm_called: bool = False,
        output_leak_caught: bool = False,
        output_leak_types: str = "",
    ) -> int:
        """Insert a single masked scan record and return its row id."""
        ts = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            cursor = conn.execute(
                """
                INSERT INTO scans (
                    timestamp,
                    prompt_masked,
                    verdict,
                    regex_score,
                    regex_verdict,
                    tfidf_score,
                    distilbert_score,
                    reason,
                    llm_called,
                    output_leak_caught,
                    output_leak_types
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    ts,
                    prompt_masked,
                    verdict,
                    float(regex_score),
                    regex_verdict,
                    float(tfidf_score),
                    float(distilbert_score),
                    reason,
                    int(llm_called),
                    int(output_leak_caught),
                    output_leak_types,
                ),
            )
            conn.commit()
            return int(cursor.lastrowid)

    def fetch_history(
        self,
        limit: int = 100,
        *,
        verdict: str | None = None,
        search: str | None = None,
    ) -> list[dict[str, object]]:
        """Return the most recent scan records with optional verdict and search filters."""
        clauses: list[str] = []
        params: list[object] = []

        if verdict and verdict.upper() in {"ALLOW", "FLAG", "BLOCK"}:
            clauses.append("verdict = ?")
            params.append(verdict.upper())

        if search and search.strip():
            like = f"%{search.strip()}%"
            clauses.append("(prompt_masked LIKE ? OR reason LIKE ? OR output_leak_types LIKE ?)")
            params.extend([like, like, like])

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(int(limit))

        with self._connect() as conn:
            rows = conn.execute(
                f"""
                SELECT id, timestamp, prompt_masked, verdict,
                       regex_score, regex_verdict, tfidf_score, distilbert_score,
                       reason, llm_called, output_leak_caught, output_leak_types
                FROM scans
                {where_sql}
                ORDER BY id DESC
                LIMIT ?
                """,
                tuple(params),
            ).fetchall()
        return [dict(row) for row in rows]

    def fetch_verdict_counts(self) -> dict[str, int]:
        """Return total counts for ALLOW, FLAG, and BLOCK."""
        counts = {"ALLOW": 0, "FLAG": 0, "BLOCK": 0}
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT verdict, COUNT(*) AS cnt FROM scans GROUP BY verdict"
            ).fetchall()
        for row in rows:
            verdict = str(row["verdict"])
            if verdict in counts:
                counts[verdict] = int(row["cnt"])
        return counts

    def fetch_dashboard_summary(self) -> dict[str, object]:
        """Return aggregate counts and average layer scores from SQLite."""
        counts = self.fetch_verdict_counts()
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT
                    COUNT(*) AS total,
                    COALESCE(AVG(regex_score), 0.0) AS avg_regex,
                    COALESCE(AVG(tfidf_score), 0.0) AS avg_tfidf,
                    COALESCE(AVG(distilbert_score), 0.0) AS avg_distilbert,
                    COALESCE(SUM(llm_called), 0) AS llm_called_count,
                    COALESCE(SUM(output_leak_caught), 0) AS output_leaks_caught
                FROM scans
                """
            ).fetchone()
        return {
            "counts": counts,
            "total": int(row["total"]) if row else 0,
            "avg_scores": {
                "regex": round(float(row["avg_regex"]), 4) if row else 0.0,
                "tfidf": round(float(row["avg_tfidf"]), 4) if row else 0.0,
                "distilbert": round(float(row["avg_distilbert"]), 4) if row else 0.0,
            },
            "llm_called_count": int(row["llm_called_count"]) if row else 0,
            "output_leaks_caught": int(row["output_leaks_caught"]) if row else 0,
        }


scan_db = ScanDatabase()
