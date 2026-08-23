"""Make a small SQLite db so the sql_query tool has something to hit.

    python scripts/make_structured_db.py
    arag ask "how many GPU-hours did the retrieval experiments use in total?"

The tool only registers itself if the db file exists, so running this is what
turns it on.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

DB_PATH = Path(__file__).resolve().parents[1] / "data" / "structured.db"

ROWS = [
    ("exp-001", "baseline dense only", "bge-small", 0.612, 0.71, 41.0, 12.5),
    ("exp-002", "dense + bm25 rrf", "bge-small", 0.741, 0.83, 46.0, 12.5),
    ("exp-003", "dense + bm25 + rerank", "bge-small", 0.812, 0.89, 128.0, 31.0),
    ("exp-004", "dense + bm25 + rerank + mmr", "bge-small", 0.826, 0.91, 141.0, 31.0),
    ("exp-005", "dense only", "bge-large", 0.688, 0.78, 96.0, 74.0),
    ("exp-006", "dense + bm25 + rerank", "bge-large", 0.844, 0.92, 187.0, 96.5),
]


def main() -> None:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    DB_PATH.unlink(missing_ok=True)
    connection = sqlite3.connect(DB_PATH)
    connection.execute(
        """
        CREATE TABLE experiments (
            id            TEXT PRIMARY KEY,
            configuration TEXT NOT NULL,
            embedder      TEXT NOT NULL,
            ndcg_at_10    REAL NOT NULL,
            hit_rate      REAL NOT NULL,
            latency_ms    REAL NOT NULL,
            gpu_hours     REAL NOT NULL
        )
        """
    )
    connection.executemany("INSERT INTO experiments VALUES (?,?,?,?,?,?,?)", ROWS)
    connection.commit()
    connection.close()
    print(f"wrote {len(ROWS)} rows to {DB_PATH}")


if __name__ == "__main__":
    main()
