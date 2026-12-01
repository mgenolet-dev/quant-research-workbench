from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import duckdb

from qrw.domain.models import Hypothesis

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS hypotheses (
    hypothesis_id TEXT PRIMARY KEY,
    domain TEXT NOT NULL,
    family_name TEXT NOT NULL,
    rationale TEXT NOT NULL,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS candidates (
    candidate_id TEXT PRIMARY KEY,
    hypothesis_id TEXT REFERENCES hypotheses(hypothesis_id),
    raw_expression TEXT NOT NULL,
    canonical_ast_hash TEXT UNIQUE,
    ast_depth INTEGER,
    param_count INTEGER,
    source TEXT NOT NULL,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS experiment_runs (
    run_id TEXT PRIMARY KEY,
    candidate_id TEXT REFERENCES candidates(candidate_id),
    engine TEXT NOT NULL,
    universe_or_symbol TEXT,
    sharpe DOUBLE,
    fitness DOUBLE,
    turnover DOUBLE,
    returns_ann DOUBLE,
    max_drawdown DOUBLE,
    self_corr DOUBLE,
    trial_count_at_run INTEGER,
    deflated_sharpe_prob DOUBLE,
    status TEXT NOT NULL,
    raw_payload JSON,
    executed_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS brain_fields (
    field_id TEXT PRIMARY KEY,
    category TEXT NOT NULL,
    coverage DOUBLE NOT NULL,
    alpha_count INTEGER NOT NULL,
    description TEXT NOT NULL
);
"""


class DuckDBStore:
    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)

    def init_schema(self) -> None:
        with duckdb.connect(str(self.db_path)) as conn:
            conn.execute(SCHEMA_SQL)

    def upsert_hypothesis(self, hyp: Hypothesis) -> None:
        sql = """
        INSERT INTO hypotheses (hypothesis_id, domain, family_name, rationale)
        VALUES (?, ?, ?, ?)
        ON CONFLICT (hypothesis_id) DO UPDATE SET
            domain = excluded.domain,
            family_name = excluded.family_name,
            rationale = excluded.rationale
        """
        with duckdb.connect(str(self.db_path)) as conn:
            conn.execute(sql, [hyp.hypothesis_id, hyp.domain, hyp.family_name, hyp.rationale])

    def get_candidate_id_by_hash(self, canonical_hash: str) -> str | None:
        sql = "SELECT candidate_id FROM candidates WHERE canonical_ast_hash = ? LIMIT 1"
        with duckdb.connect(str(self.db_path)) as conn:
            row = conn.execute(sql, [canonical_hash]).fetchone()
            return str(row[0]) if row else None

    def has_canonical_hash(self, canonical_hash: str) -> bool:
        sql = "SELECT 1 FROM candidates WHERE canonical_ast_hash = ? LIMIT 1"
        with duckdb.connect(str(self.db_path)) as conn:
            return conn.execute(sql, [canonical_hash]).fetchone() is not None

    def upsert_candidate(
        self,
        candidate_id: str,
        hypothesis_id: str,
        raw_expression: str,
        canonical_ast_hash: str,
        ast_depth: int,
        param_count: int,
        source: str,
    ) -> None:
        sql = """
        INSERT INTO candidates (
            candidate_id, hypothesis_id, raw_expression,
            canonical_ast_hash, ast_depth, param_count, source
        )
        VALUES (?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT (candidate_id) DO NOTHING
        """
        with duckdb.connect(str(self.db_path)) as conn:
            conn.execute(
                sql,
                [
                    candidate_id,
                    hypothesis_id,
                    raw_expression,
                    canonical_ast_hash,
                    ast_depth,
                    param_count,
                    source,
                ],
            )

    def record_run(
        self,
        run_id: str,
        candidate_id: str,
        engine: str,
        universe_or_symbol: str,
        sharpe: float,
        turnover: float,
        returns_ann: float,
        max_drawdown: float,
        trial_count_at_run: int,
        deflated_sharpe_prob: float,
        status: str,
        raw_payload: dict[str, Any],
        fitness: float | None = None,
        self_corr: float | None = None,
    ) -> None:
        sql = """
        INSERT INTO experiment_runs (
            run_id, candidate_id, engine, universe_or_symbol,
            sharpe, fitness, turnover, returns_ann, max_drawdown,
            self_corr, trial_count_at_run, deflated_sharpe_prob,
            status, raw_payload
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """
        with duckdb.connect(str(self.db_path)) as conn:
            conn.execute(
                sql,
                [
                    run_id,
                    candidate_id,
                    engine,
                    universe_or_symbol,
                    sharpe,
                    fitness,
                    turnover,
                    returns_ann,
                    max_drawdown,
                    self_corr,
                    trial_count_at_run,
                    deflated_sharpe_prob,
                    status,
                    json.dumps(raw_payload),
                ],
            )

    def count_family_trials(self, family_name: str) -> int:
        query = """
        SELECT COUNT(r.run_id)
        FROM experiment_runs r
        JOIN candidates c ON r.candidate_id = c.candidate_id
        JOIN hypotheses h ON c.hypothesis_id = h.hypothesis_id
        WHERE h.family_name = ?
        """
        with duckdb.connect(str(self.db_path)) as conn:
            row = conn.execute(query, [family_name]).fetchone()
            return int(row[0]) if row else 0

    def upsert_brain_fields(self, rows: list[tuple[str, str, float, int, str]]) -> None:
        sql = """
        INSERT INTO brain_fields (field_id, category, coverage, alpha_count, description)
        VALUES (?, ?, ?, ?, ?)
        ON CONFLICT (field_id) DO UPDATE SET
            category = excluded.category,
            coverage = excluded.coverage,
            alpha_count = excluded.alpha_count,
            description = excluded.description
        """
        with duckdb.connect(str(self.db_path)) as conn:
            conn.executemany(sql, rows)

    def list_novel_fields(
        self, min_coverage: float = 0.7, max_alpha_count: int = 50000
    ) -> list[tuple[str, str, float, int]]:
        sql = """
        SELECT field_id, category, coverage, alpha_count
        FROM brain_fields
        WHERE coverage >= ? AND alpha_count <= ?
        ORDER BY alpha_count ASC, coverage DESC
        """
        with duckdb.connect(str(self.db_path)) as conn:
            rows = conn.execute(sql, [min_coverage, max_alpha_count]).fetchall()
            return [(str(r[0]), str(r[1]), float(r[2]), int(r[3])) for r in rows]

    def summary_runs(self, limit: int = 20) -> list[tuple[str, str, str, float, float, str]]:
        sql = """
        SELECT h.family_name, r.engine, c.raw_expression, r.sharpe,
               r.deflated_sharpe_prob, r.status
        FROM experiment_runs r
        JOIN candidates c ON r.candidate_id = c.candidate_id
        JOIN hypotheses h ON c.hypothesis_id = h.hypothesis_id
        ORDER BY r.executed_at DESC
        LIMIT ?
        """
        with duckdb.connect(str(self.db_path)) as conn:
            rows = conn.execute(sql, [limit]).fetchall()
            return [
                (str(r[0]), str(r[1]), str(r[2]), float(r[3]), float(r[4]), str(r[5])) for r in rows
            ]

    def get_pending_candidates(
        self, domain: str = "brain_cross_sectional", limit: int = 5
    ) -> list[tuple[str, str, str]]:
        sql = """
        SELECT c.candidate_id, h.family_name, c.raw_expression
        FROM candidates c
        JOIN hypotheses h ON c.hypothesis_id = h.hypothesis_id
        LEFT JOIN experiment_runs r ON c.candidate_id = r.candidate_id
        WHERE h.domain = ? AND r.run_id IS NULL
        ORDER BY c.created_at ASC
        LIMIT ?
        """
        with duckdb.connect(str(self.db_path)) as conn:
            rows = conn.execute(sql, [domain, limit]).fetchall()
            return [(str(r[0]), str(r[1]), str(r[2])) for r in rows]

    def recent_brain_feedback(
        self, limit: int = 8
    ) -> list[tuple[str, str, float, float, float, str]]:
        sql = """
        SELECT h.family_name, c.raw_expression,
               COALESCE(r.sharpe, 0.0), COALESCE(r.fitness, 0.0),
               COALESCE(r.turnover, 0.0), r.status
        FROM experiment_runs r
        JOIN candidates c ON r.candidate_id = c.candidate_id
        JOIN hypotheses h ON c.hypothesis_id = h.hypothesis_id
        WHERE r.engine IN ('brain_real_ui', 'brain_live')
        ORDER BY r.executed_at DESC
        LIMIT ?
        """
        with duckdb.connect(str(self.db_path)) as conn:
            rows = conn.execute(sql, [limit]).fetchall()
            return [
                (str(r[0]), str(r[1]), float(r[2]), float(r[3]), float(r[4]), str(r[5]))
                for r in rows
            ]
