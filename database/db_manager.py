"""SQLite database manager and B-tree indexing benchmark utilities."""

from __future__ import annotations

import os
import random
import sqlite3
import time
from contextlib import contextmanager
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Iterator

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DB_PATH = PROJECT_ROOT / "database" / "road_damage.db"
SCHEMA_PATH = Path(__file__).resolve().parent / "schema.sql"


class DatabaseError(Exception):
    """Custom exception raised when an SQLite database operation fails."""


class DatabaseManager:
    """Manages SQLite persistence, parameterized queries, and B-tree index analysis."""

    def __init__(self, db_path: str | Path | None = None) -> None:
        if db_path is None:
            resolved_path = DEFAULT_DB_PATH
        else:
            candidate = Path(db_path)
            resolved_path = candidate if candidate.is_absolute() else PROJECT_ROOT / candidate

        self.db_path = resolved_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.initialize_database()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        """Yield a configured SQLite connection with foreign keys enabled."""
        conn: sqlite3.Connection | None = None
        try:
            conn = sqlite3.connect(str(self.db_path), timeout=15.0)
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA foreign_keys = ON;")
            yield conn
            conn.commit()
        except sqlite3.Error as exc:
            if conn is not None:
                conn.rollback()
            raise DatabaseError(f"Database operation failed: {exc}") from exc
        finally:
            if conn is not None:
                conn.close()

    def initialize_database(self) -> None:
        """Create tables and B-tree indexes from schema.sql if they do not exist."""
        if not SCHEMA_PATH.exists():
            raise DatabaseError(f"Schema file not found at {SCHEMA_PATH}")

        schema_sql = SCHEMA_PATH.read_text(encoding="utf-8")
        try:
            with self._connect() as conn:
                conn.executescript(schema_sql)
                conn.execute("PRAGMA foreign_keys = ON;")
                # Safe forward migration for existing DB files created before confidence column
                cols = {
                    row["name"]
                    for row in conn.execute("PRAGMA table_info(detection_results);").fetchall()
                }
                if "confidence" not in cols:
                    conn.execute(
                        "ALTER TABLE detection_results ADD COLUMN confidence REAL DEFAULT 0.0;"
                    )
        except sqlite3.Error as exc:
            raise DatabaseError(f"Failed to initialize database schema: {exc}") from exc

    @staticmethod
    def _now_iso() -> str:
        return datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    @staticmethod
    def _to_relative_path(path_value: str | Path) -> str:
        """Convert path to a portable project-relative POSIX string when possible."""
        p = Path(path_value)
        if not p.is_absolute():
            return p.as_posix()
        try:
            return p.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()
        except ValueError:
            return str(p)

    # ------------------------------------------------------------------
    # CRUD & Search Operations (all parameterized)
    # ------------------------------------------------------------------

    def insert_road_image(
        self,
        image_name: str,
        image_path: str | Path,
        image_width: int,
        image_height: int,
        upload_date: str | None = None,
    ) -> int:
        """Insert a road image record and return the generated image_id."""
        if not image_name or not str(image_name).strip():
            raise ValueError("image_name must be a non-empty string.")
        if image_width <= 0 or image_height <= 0:
            raise ValueError("image_width and image_height must be positive integers.")

        rel_path = self._to_relative_path(image_path)
        ts = upload_date or self._now_iso()

        sql = """
            INSERT INTO road_images (
                image_name, image_path, upload_date, image_width, image_height
            ) VALUES (?, ?, ?, ?, ?);
        """
        with self._connect() as conn:
            cursor = conn.execute(
                sql,
                (image_name.strip(), rel_path, ts, int(image_width), int(image_height)),
            )
            return int(cursor.lastrowid)

    def insert_detection_results(
        self,
        image_id: int,
        detections: list[dict[str, Any]],
        processing_time: float,
        filter_method: str = "Gaussian",
        enhancement_method: str = "CLAHE",
        edge_method: str = "Canny",
        output_image_path: str | Path = "",
        detection_date: str | None = None,
    ) -> list[int]:
        """Insert extracted candidate region records for a given image_id."""
        if not detections:
            return []

        ts = detection_date or self._now_iso()
        rel_out = self._to_relative_path(output_image_path) if output_image_path else ""

        sql = """
            INSERT INTO detection_results (
                image_id, defect_type, area, perimeter, aspect_ratio,
                edge_density, processing_time, detection_date,
                bbox_x, bbox_y, bbox_w, bbox_h, circularity, solidity, confidence,
                filter_method, enhancement_method, edge_method, output_image_path
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
        """
        inserted_ids: list[int] = []
        with self._connect() as conn:
            for item in detections:
                cursor = conn.execute(
                    sql,
                    (
                        int(image_id),
                        str(item["defect_type"]),
                        float(item["area"]),
                        float(item["perimeter"]),
                        float(item["aspect_ratio"]),
                        float(item["edge_density"]),
                        float(processing_time),
                        ts,
                        int(item.get("bbox_x", 0)),
                        int(item.get("bbox_y", 0)),
                        int(item.get("bbox_w", 0)),
                        int(item.get("bbox_h", 0)),
                        float(item.get("circularity", 0.0)),
                        float(item.get("solidity", 0.0)),
                        float(item.get("confidence", 0.0)),
                        str(filter_method),
                        str(enhancement_method),
                        str(edge_method),
                        rel_out,
                    ),
                )
                inserted_ids.append(int(cursor.lastrowid))
        return inserted_ids

    def get_all_images(self) -> list[dict[str, Any]]:
        """Retrieve all stored road images along with candidate detection counts."""
        sql = """
            SELECT
                ri.image_id,
                ri.image_name,
                ri.image_path,
                ri.upload_date,
                ri.image_width,
                ri.image_height,
                COUNT(dr.result_id) AS candidate_count,
                MAX(dr.detection_date) AS last_detection_date,
                MAX(dr.output_image_path) AS output_image_path
            FROM road_images ri
            LEFT JOIN detection_results dr ON ri.image_id = dr.image_id
            GROUP BY ri.image_id
            ORDER BY ri.upload_date DESC, ri.image_id DESC;
        """
        with self._connect() as conn:
            rows = conn.execute(sql).fetchall()
            return [dict(row) for row in rows]

    def get_image_by_id(self, image_id: int) -> dict[str, Any] | None:
        """Retrieve a single road_images row by primary key."""
        sql = """
            SELECT image_id, image_name, image_path, upload_date, image_width, image_height
            FROM road_images
            WHERE image_id = ?;
        """
        with self._connect() as conn:
            row = conn.execute(sql, (int(image_id),)).fetchone()
            return dict(row) if row else None

    def get_detections_by_image(self, image_id: int) -> list[dict[str, Any]]:
        """Retrieve all detection_results associated with a specific image_id."""
        sql = """
            SELECT
                dr.*,
                ri.image_name,
                ri.image_path
            FROM detection_results dr
            INNER JOIN road_images ri ON dr.image_id = ri.image_id
            WHERE dr.image_id = ?
            ORDER BY dr.area DESC, dr.result_id ASC;
        """
        with self._connect() as conn:
            rows = conn.execute(sql, (int(image_id),)).fetchall()
            return [dict(row) for row in rows]

    def get_all_detections(self) -> list[dict[str, Any]]:
        """Retrieve all detection records joined with image metadata."""
        sql = """
            SELECT
                dr.*,
                ri.image_name,
                ri.image_path,
                ri.upload_date,
                ri.image_width,
                ri.image_height
            FROM detection_results dr
            INNER JOIN road_images ri ON dr.image_id = ri.image_id
            ORDER BY dr.detection_date DESC, dr.result_id DESC;
        """
        with self._connect() as conn:
            rows = conn.execute(sql).fetchall()
            return [dict(row) for row in rows]

    def search_detections(
        self,
        defect_type: str | None = None,
        start_date: str | None = None,
        end_date: str | None = None,
        image_id: int | None = None,
        min_area: float | None = None,
    ) -> list[dict[str, Any]]:
        """Search detection_results using parameterized filters."""
        clauses: list[str] = []
        params: list[Any] = []

        if defect_type and defect_type != "All":
            if defect_type == "All Crack-like":
                clauses.append("dr.defect_type LIKE ?")
                params.append("%Crack-like%")
            else:
                clauses.append("dr.defect_type = ?")
                params.append(defect_type)

        if start_date:
            clauses.append("dr.detection_date >= ?")
            params.append(f"{start_date} 00:00:00" if len(start_date) == 10 else start_date)

        if end_date:
            clauses.append("dr.detection_date <= ?")
            params.append(f"{end_date} 23:59:59" if len(end_date) == 10 else end_date)

        if image_id is not None:
            clauses.append("dr.image_id = ?")
            params.append(int(image_id))

        if min_area is not None and min_area > 0:
            clauses.append("dr.area >= ?")
            params.append(float(min_area))

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"""
            SELECT
                dr.*,
                ri.image_name,
                ri.image_path,
                ri.upload_date
            FROM detection_results dr
            INNER JOIN road_images ri ON dr.image_id = ri.image_id
            {where_sql}
            ORDER BY dr.detection_date DESC, dr.result_id DESC;
        """
        with self._connect() as conn:
            rows = conn.execute(sql, tuple(params)).fetchall()
            return [dict(row) for row in rows]

    def get_distinct_defect_types(self) -> list[str]:
        """Return distinct defect_type values stored in detection_results."""
        sql = "SELECT DISTINCT defect_type FROM detection_results ORDER BY defect_type ASC;"
        with self._connect() as conn:
            rows = conn.execute(sql).fetchall()
            return [str(row["defect_type"]) for row in rows]

    def get_dashboard_summary(self) -> dict[str, Any]:
        """Compute aggregate counts and recent processing history for the dashboard."""
        with self._connect() as conn:
            total_images = conn.execute(
                "SELECT COUNT(*) AS cnt FROM road_images;"
            ).fetchone()["cnt"]

            total_candidates = conn.execute(
                "SELECT COUNT(*) AS cnt FROM detection_results;"
            ).fetchone()["cnt"]

            crack_candidates = conn.execute(
                "SELECT COUNT(*) AS cnt FROM detection_results WHERE defect_type LIKE ?;",
                ("%Crack-like%",),
            ).fetchone()["cnt"]

            pothole_candidates = conn.execute(
                "SELECT COUNT(*) AS cnt FROM detection_results WHERE defect_type LIKE ?;",
                ("%Pothole-like%",),
            ).fetchone()["cnt"]

            avg_time_row = conn.execute(
                "SELECT AVG(processing_time) AS avg_time FROM detection_results;"
            ).fetchone()
            avg_processing_time = float(avg_time_row["avg_time"] or 0.0)

            breakdown_rows = conn.execute(
                """
                SELECT defect_type, COUNT(*) AS count, ROUND(AVG(area), 2) AS avg_area
                FROM detection_results
                GROUP BY defect_type
                ORDER BY count DESC;
                """
            ).fetchall()

            recent_history_rows = conn.execute(
                """
                SELECT
                    ri.image_id,
                    ri.image_name,
                    ri.upload_date,
                    ri.image_width,
                    ri.image_height,
                    COUNT(dr.result_id) AS candidate_count,
                    ROUND(COALESCE(MAX(dr.processing_time), 0.0), 4) AS processing_time,
                    COALESCE(MAX(dr.filter_method), '-') AS filter_method,
                    COALESCE(MAX(dr.edge_method), '-') AS edge_method
                FROM road_images ri
                LEFT JOIN detection_results dr ON ri.image_id = dr.image_id
                GROUP BY ri.image_id
                ORDER BY ri.upload_date DESC, ri.image_id DESC
                LIMIT 10;
                """
            ).fetchall()

        return {
            "total_images": int(total_images),
            "total_candidates": int(total_candidates),
            "crack_candidates": int(crack_candidates),
            "pothole_candidates": int(pothole_candidates),
            "avg_processing_time": avg_processing_time,
            "defect_breakdown": [dict(r) for r in breakdown_rows],
            "recent_history": [dict(r) for r in recent_history_rows],
        }

    def delete_image(self, image_id: int) -> bool:
        """Delete an image record (and cascade-delete its detection_results)."""
        with self._connect() as conn:
            cursor = conn.execute(
                "DELETE FROM road_images WHERE image_id = ?;",
                (int(image_id),),
            )
            return cursor.rowcount > 0

    # ------------------------------------------------------------------
    # B-Tree Indexing Inspection & Repeatable Benchmark
    # ------------------------------------------------------------------

    def get_schema_indexes(self) -> list[dict[str, Any]]:
        """List explicit B-tree indexes defined in the database along with their SQL."""
        sql = """
            SELECT name, tbl_name, sql
            FROM sqlite_master
            WHERE type = 'index' AND sql IS NOT NULL
            ORDER BY tbl_name, name;
        """
        with self._connect() as conn:
            rows = conn.execute(sql).fetchall()
            indexes: list[dict[str, Any]] = []
            for row in rows:
                info_rows = conn.execute(f"PRAGMA index_info('{row['name']}');").fetchall()
                columns = [info["name"] for info in info_rows]
                indexes.append(
                    {
                        "index_name": row["name"],
                        "table_name": row["tbl_name"],
                        "columns": ", ".join(columns),
                        "sql": row["sql"],
                    }
                )
            return indexes

    def explain_query_plan(self, sql: str, params: tuple[Any, ...] = ()) -> list[dict[str, Any]]:
        """Run EXPLAIN QUERY PLAN on the active database for a given SQL query."""
        stripped = sql.strip().rstrip(";")
        explain_sql = f"EXPLAIN QUERY PLAN {stripped};"
        with self._connect() as conn:
            rows = conn.execute(explain_sql, params).fetchall()
            return [dict(row) for row in rows]

    @staticmethod
    def run_indexing_benchmark(
        num_rows: int = 40000,
        trials: int = 5,
        seed: int = 42,
    ) -> dict[str, Any]:
        """
        Run a repeatable, isolated SQLite B-tree benchmark comparing identical queries
        on an unindexed table vs. a B-tree indexed table.

        Uses an isolated in-memory SQLite database so the persisted project database
        is never altered. All execution times are measured using time.perf_counter().
        """
        if num_rows < 1000:
            raise ValueError("num_rows must be at least 1000 for meaningful benchmarking.")
        if trials < 1:
            raise ValueError("trials must be at least 1.")

        rng = random.Random(seed)
        num_images = max(100, num_rows // 20)
        base_dt = datetime(2026, 1, 1, 8, 0, 0)

        # Distribution with a rare target value ('Severe Pothole-like Candidate')
        # plus realistic defect types so B-tree selectivity is clearly measurable.
        defect_choices = [
            "Longitudinal Crack-like Candidate",
            "Transverse Crack-like Candidate",
            "Pothole-like Candidate",
            "Irregular Crack-like Candidate",
        ]
        defect_weights = [0.40, 0.35, 0.20, 0.05]

        rows_data: list[tuple[Any, ...]] = []
        for idx in range(num_rows):
            img_id = rng.randint(1, num_images)
            # Inject ~0.5% rare defect category and ~1% target date window
            if idx % 200 == 0:
                d_type = "Alligator Crack-like Candidate"
            else:
                d_type = rng.choices(defect_choices, weights=defect_weights, k=1)[0]

            day_offset = rng.randint(0, 364)
            sec_offset = rng.randint(0, 86399)
            d_date = (base_dt + timedelta(days=day_offset, seconds=sec_offset)).strftime(
                "%Y-%m-%d %H:%M:%S"
            )
            area = round(rng.uniform(45.0, 12000.0), 2)
            perimeter = round(rng.uniform(25.0, 950.0), 2)
            aspect = round(rng.uniform(1.0, 18.0), 3)
            edge_density = round(rng.uniform(0.05, 0.85), 4)
            proc_time = round(rng.uniform(0.02, 0.35), 4)
            rows_data.append(
                (img_id, d_type, area, perimeter, aspect, edge_density, proc_time, d_date)
            )

        target_image_id = max(1, num_images // 2)
        target_defect = "Alligator Crack-like Candidate"
        target_date_start = "2026-06-15 00:00:00"
        target_date_end = "2026-06-16 23:59:59"

        conn = sqlite3.connect(":memory:")
        conn.row_factory = sqlite3.Row
        try:
            # 1. Create identical unindexed and indexed tables
            for tbl in ("det_no_index", "det_with_index"):
                conn.execute(
                    f"""
                    CREATE TABLE {tbl} (
                        result_id INTEGER PRIMARY KEY AUTOINCREMENT,
                        image_id INTEGER NOT NULL,
                        defect_type TEXT NOT NULL,
                        area REAL NOT NULL,
                        perimeter REAL NOT NULL,
                        aspect_ratio REAL NOT NULL,
                        edge_density REAL NOT NULL,
                        processing_time REAL NOT NULL,
                        detection_date TEXT NOT NULL
                    );
                    """
                )

            insert_template = """
                INSERT INTO {tbl} (
                    image_id, defect_type, area, perimeter, aspect_ratio,
                    edge_density, processing_time, detection_date
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?);
            """
            conn.executemany(insert_template.format(tbl="det_no_index"), rows_data)
            conn.executemany(insert_template.format(tbl="det_with_index"), rows_data)

            # 2. Build B-tree indexes on det_with_index
            index_build_start = time.perf_counter()
            index_ddls = [
                "CREATE INDEX idx_bench_defect_type ON det_with_index(defect_type);",
                "CREATE INDEX idx_bench_image_id ON det_with_index(image_id);",
                "CREATE INDEX idx_bench_date ON det_with_index(detection_date);",
            ]
            for ddl in index_ddls:
                conn.execute(ddl)
            conn.execute("ANALYZE;")
            index_build_ms = (time.perf_counter() - index_build_start) * 1000.0
            conn.commit()

            query_specs = [
                {
                    "label": "Filter by defect_type (Selective Equality)",
                    "column": "defect_type",
                    "sql_template": (
                        "SELECT result_id, image_id, area, detection_date "
                        "FROM {tbl} WHERE defect_type = ?;"
                    ),
                    "params": (target_defect,),
                },
                {
                    "label": "Filter by image_id (Foreign Key Lookup)",
                    "column": "image_id",
                    "sql_template": (
                        "SELECT result_id, defect_type, area, aspect_ratio "
                        "FROM {tbl} WHERE image_id = ?;"
                    ),
                    "params": (target_image_id,),
                },
                {
                    "label": "Filter by detection_date (B-Tree Range Scan)",
                    "column": "detection_date",
                    "sql_template": (
                        "SELECT result_id, image_id, defect_type, detection_date "
                        "FROM {tbl} WHERE detection_date BETWEEN ? AND ?;"
                    ),
                    "params": (target_date_start, target_date_end),
                },
            ]

            results: list[dict[str, Any]] = []
            for spec in query_specs:
                q_no_idx = spec["sql_template"].format(tbl="det_no_index")
                q_idx = spec["sql_template"].format(tbl="det_with_index")
                params = spec["params"]

                plan_no_idx = [
                    dict(r)["detail"]
                    for r in conn.execute(f"EXPLAIN QUERY PLAN {q_no_idx}", params).fetchall()
                ]
                plan_idx = [
                    dict(r)["detail"]
                    for r in conn.execute(f"EXPLAIN QUERY PLAN {q_idx}", params).fetchall()
                ]

                no_idx_times: list[float] = []
                idx_times: list[float] = []
                matched_rows_no_idx = 0
                matched_rows_idx = 0

                for _ in range(trials):
                    t0 = time.perf_counter()
                    res_a = conn.execute(q_no_idx, params).fetchall()
                    t1 = time.perf_counter()
                    no_idx_times.append((t1 - t0) * 1000.0)
                    matched_rows_no_idx = len(res_a)

                    t2 = time.perf_counter()
                    res_b = conn.execute(q_idx, params).fetchall()
                    t3 = time.perf_counter()
                    idx_times.append((t3 - t2) * 1000.0)
                    matched_rows_idx = len(res_b)

                avg_no_idx = sum(no_idx_times) / len(no_idx_times)
                avg_idx = sum(idx_times) / len(idx_times)
                speedup = avg_no_idx / avg_idx if avg_idx > 0 else 0.0

                results.append(
                    {
                        "query_label": spec["label"],
                        "indexed_column": spec["column"],
                        "matched_rows": matched_rows_idx,
                        "counts_match": matched_rows_no_idx == matched_rows_idx,
                        "no_index_avg_ms": round(avg_no_idx, 4),
                        "no_index_min_ms": round(min(no_idx_times), 4),
                        "indexed_avg_ms": round(avg_idx, 4),
                        "indexed_min_ms": round(min(idx_times), 4),
                        "speedup_x": round(speedup, 2),
                        "plan_no_index": " | ".join(plan_no_idx),
                        "plan_indexed": " | ".join(plan_idx),
                    }
                )

            return {
                "num_rows": num_rows,
                "num_images": num_images,
                "trials": trials,
                "index_build_ms": round(index_build_ms, 3),
                "index_ddls": index_ddls,
                "benchmarks": results,
            }
        finally:
            conn.close()
