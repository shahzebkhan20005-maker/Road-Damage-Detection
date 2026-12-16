-- Road Damage Detection and Analysis System
-- SQLite Database Schema with Foreign Key Constraints and B-Tree Indexes

PRAGMA foreign_keys = ON;

-- Table 1: Stores uploaded / processed road surface image metadata
CREATE TABLE IF NOT EXISTS road_images (
    image_id INTEGER PRIMARY KEY AUTOINCREMENT,
    image_name TEXT NOT NULL,
    image_path TEXT NOT NULL,
    upload_date TEXT NOT NULL,
    image_width INTEGER NOT NULL CHECK (image_width > 0),
    image_height INTEGER NOT NULL CHECK (image_height > 0)
);

-- Table 2: Stores extracted candidate defect features and detection metadata
CREATE TABLE IF NOT EXISTS detection_results (
    result_id INTEGER PRIMARY KEY AUTOINCREMENT,
    image_id INTEGER NOT NULL,
    defect_type TEXT NOT NULL,
    area REAL NOT NULL CHECK (area >= 0),
    perimeter REAL NOT NULL CHECK (perimeter >= 0),
    aspect_ratio REAL NOT NULL CHECK (aspect_ratio >= 0),
    edge_density REAL NOT NULL CHECK (edge_density >= 0),
    processing_time REAL NOT NULL CHECK (processing_time >= 0),
    detection_date TEXT NOT NULL,
    bbox_x INTEGER DEFAULT 0,
    bbox_y INTEGER DEFAULT 0,
    bbox_w INTEGER DEFAULT 0,
    bbox_h INTEGER DEFAULT 0,
    circularity REAL DEFAULT 0.0,
    solidity REAL DEFAULT 0.0,
    confidence REAL DEFAULT 0.0,
    filter_method TEXT DEFAULT 'Gaussian',
    enhancement_method TEXT DEFAULT 'CLAHE',
    edge_method TEXT DEFAULT 'Canny',
    output_image_path TEXT DEFAULT '',
    FOREIGN KEY (image_id) REFERENCES road_images(image_id) ON DELETE CASCADE
);

-- B-Tree Indexes on frequently queried columns
CREATE INDEX IF NOT EXISTS idx_detection_defect_type
    ON detection_results(defect_type);

CREATE INDEX IF NOT EXISTS idx_detection_image_id
    ON detection_results(image_id);

CREATE INDEX IF NOT EXISTS idx_detection_date
    ON detection_results(detection_date);

CREATE INDEX IF NOT EXISTS idx_road_images_upload_date
    ON road_images(upload_date);
