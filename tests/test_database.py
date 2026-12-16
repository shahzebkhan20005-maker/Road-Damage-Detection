"""Unit and integration tests for SQLite database operations and B-tree indexing."""

from __future__ import annotations

from pathlib import Path

import pytest

from database.db_manager import DatabaseError, DatabaseManager


@pytest.fixture()
def temp_db(tmp_path: Path) -> DatabaseManager:
    db_file = tmp_path / "test_road_damage.db"
    return DatabaseManager(db_path=db_file)


def test_schema_and_indexes_created(temp_db: DatabaseManager) -> None:
    indexes = temp_db.get_schema_indexes()
    index_names = {idx["index_name"] for idx in indexes}
    assert "idx_detection_defect_type" in index_names
    assert "idx_detection_image_id" in index_names
    assert "idx_detection_date" in index_names


def test_foreign_key_constraint_enforced(temp_db: DatabaseManager) -> None:
    with pytest.raises(DatabaseError):
        temp_db.insert_detection_results(
            image_id=99999,
            detections=[
                {
                    "defect_type": "Pothole-like Candidate",
                    "area": 420.0,
                    "perimeter": 88.0,
                    "aspect_ratio": 1.3,
                    "edge_density": 0.41,
                }
            ],
            processing_time=0.05,
        )


def test_crud_search_persistence_and_cascade(tmp_path: Path) -> None:
    db_file = tmp_path / "persisted.db"
    db1 = DatabaseManager(db_path=db_file)

    img_id = db1.insert_road_image(
        image_name="road_01.jpg",
        image_path="uploads/road_01.jpg",
        image_width=720,
        image_height=540,
        upload_date="2026-10-01 10:00:00",
    )
    assert img_id > 0

    inserted = db1.insert_detection_results(
        image_id=img_id,
        detections=[
            {
                "defect_type": "Longitudinal Crack-like Candidate",
                "area": 610.5,
                "perimeter": 240.0,
                "aspect_ratio": 7.4,
                "edge_density": 0.32,
                "bbox_x": 100,
                "bbox_y": 20,
                "bbox_w": 25,
                "bbox_h": 185,
                "circularity": 0.13,
                "solidity": 0.68,
            },
            {
                "defect_type": "Pothole-like Candidate",
                "area": 1850.0,
                "perimeter": 175.0,
                "aspect_ratio": 1.25,
                "edge_density": 0.54,
                "bbox_x": 300,
                "bbox_y": 200,
                "bbox_w": 55,
                "bbox_h": 44,
                "circularity": 0.76,
                "solidity": 0.91,
            },
        ],
        processing_time=0.042,
        detection_date="2026-10-01 10:00:05",
        output_image_path="outputs/road_01_out.png",
    )
    assert len(inserted) == 2

    # Simulate application restart by creating a new DatabaseManager pointing to the same file
    db2 = DatabaseManager(db_path=db_file)
    all_imgs = db2.get_all_images()
    assert len(all_imgs) == 1
    assert all_imgs[0]["candidate_count"] == 2

    by_img = db2.get_detections_by_image(img_id)
    assert len(by_img) == 2

    potholes = db2.search_detections(defect_type="Pothole-like Candidate")
    assert len(potholes) == 1
    assert potholes[0]["area"] == pytest.approx(1850.0)

    cracks = db2.search_detections(defect_type="All Crack-like")
    assert len(cracks) == 1
    assert cracks[0]["defect_type"] == "Longitudinal Crack-like Candidate"

    date_hits = db2.search_detections(start_date="2026-10-01", end_date="2026-10-01")
    assert len(date_hits) == 2

    date_miss = db2.search_detections(start_date="2026-11-01", end_date="2026-11-30")
    assert len(date_miss) == 0

    summary = db2.get_dashboard_summary()
    assert summary["total_images"] == 1
    assert summary["total_candidates"] == 2
    assert summary["crack_candidates"] == 1
    assert summary["pothole_candidates"] == 1

    # Cascade delete
    assert db2.delete_image(img_id) is True
    assert db2.get_all_detections() == []


def test_explain_query_plan_uses_btree_indexes(temp_db: DatabaseManager) -> None:
    plans = [
        temp_db.explain_query_plan(
            "SELECT result_id FROM detection_results WHERE defect_type = ?;",
            ("Pothole-like Candidate",),
        ),
        temp_db.explain_query_plan(
            "SELECT result_id FROM detection_results WHERE image_id = ?;",
            (1,),
        ),
        temp_db.explain_query_plan(
            "SELECT result_id FROM detection_results WHERE detection_date BETWEEN ? AND ?;",
            ("2026-01-01 00:00:00", "2026-12-31 23:59:59"),
        ),
    ]
    for plan_rows in plans:
        combined = " ".join(r["detail"] for r in plan_rows).upper()
        assert "USING INDEX" in combined or "USING COVERING INDEX" in combined


def test_indexing_benchmark_executes_and_verifies_plans() -> None:
    report = DatabaseManager.run_indexing_benchmark(num_rows=5000, trials=3, seed=7)
    assert report["num_rows"] == 5000
    assert report["trials"] == 3
    assert len(report["benchmarks"]) == 3

    for entry in report["benchmarks"]:
        assert entry["counts_match"] is True
        assert entry["no_index_avg_ms"] >= 0.0
        assert entry["indexed_avg_ms"] >= 0.0
        assert "SCAN" in entry["plan_no_index"].upper()
        plan_idx_up = entry["plan_indexed"].upper()
        assert "USING INDEX" in plan_idx_up or "USING COVERING INDEX" in plan_idx_up
