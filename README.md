# Road Damage Detection and Analysis System

**Course Integration Project:** Digital Image Processing (DIP) + Advanced Database Management Systems

A lightweight, portable Python & Streamlit application that uses **classical Digital Image Processing** (without deep learning or pre-trained neural networks) to detect candidate road surface damage—such as **pothole-like regions**, **longitudinal cracks**, and **transverse cracks**—while persisting image metadata, extracted geometric features, and processing telemetry in a relational **SQLite** database with **B-Tree indexing**.

> **Important Disclaimer:** Classical image processing identifies visual contrast, edge, and shape anomalies as **candidate damaged regions**. It does not guarantee perfectly accurate pothole or crack classification under arbitrary lighting, shadows, or pavement markings.

---

## Project Structure

```text
Road_Damage_Detection/
├── app.py                        # Multi-section Streamlit GUI application
├── requirements.txt              # Python package dependencies
├── README.md                     # Documentation & demonstration guide
├── database/
│   ├── __init__.py
│   ├── schema.sql                # Relational tables (road_images, detection_results) + B-Tree indexes
│   └── db_manager.py             # Parameterized SQLite CRUD, EXPLAIN QUERY PLAN, and indexing benchmark
├── processing/
│   ├── __init__.py
│   ├── preprocessing.py          # Aspect-preserving resize, grayscale, Gaussian & Median filtering
│   ├── enhancement.py            # Percentile contrast stretching and CLAHE
│   ├── edge_detection.py         # Canny, Sobel gradient magnitude, and Adaptive Thresholding
│   ├── segmentation.py           # Morphological opening/closing, SciPy hole fill, connected components
│   ├── feature_extraction.py     # Area, perimeter, aspect ratio, edge density, circularity, solidity, PCA angle
│   ├── pipeline.py               # Configurable end-to-end classical DIP pipeline
│   └── evaluation.py             # IoU, Precision, Recall, F1, MSE, PSNR, SSIM & filter/edge comparisons
├── utils/
│   ├── __init__.py
│   ├── image_utils.py            # Portable path helpers, overlay drawing, Matplotlib comparison figures
│   └── sample_generator.py       # Synthetic road surface sample & ground-truth mask generator
├── assets/
│   └── samples/                  # Built-in sample images, ground-truth masks, and reference images
├── uploads/                      # Saved original uploaded images (relative paths)
├── outputs/                      # Saved annotated detection outputs & summary figures
└── tests/
    ├── __init__.py
    ├── test_database.py          # Database CRUD, foreign key, cascade, persistence, and B-Tree tests
    └── test_processing.py        # Classical DIP pipeline and evaluation metric tests
```

---

## Installation & Setup (Windows)

1. **Open PowerShell or Command Prompt** inside the project root (`Road_Damage_Detection/`).
2. **Install dependencies** (recommended via `py -m pip` on Windows):
   ```powershell
   py -m pip install -r requirements.txt
   ```
   *(If `python` is on your PATH, `pip install -r requirements.txt` also works.)*
3. *(Optional)* Regenerate sample road images & ground-truth masks:
   ```powershell
   py -m utils.sample_generator
   ```

---

## Running Tests

Run the full automated test suite with `pytest`:

```powershell
py -m pytest -v
```

---

## Running the Streamlit Application

Launch the interactive GUI:

```powershell
py -m streamlit run app.py
```

The app opens in your browser (typically `http://localhost:8501`). All uploaded images (`uploads/`), annotated outputs (`outputs/`), and database records (`database/road_damage.db`) use relative paths and persist across application restarts.

---

## Implemented DIP Techniques

1. **Preprocessing (`processing/preprocessing.py`)**:
   - Resizes large images proportionally (`cv2.INTER_AREA`) while preserving the original uploaded image on disk.
   - Converts BGR/RGB frames to 8-bit grayscale.
   - Applies configurable **Gaussian Blur** or **Median Filtering** to reduce asphalt aggregate noise.
2. **Image Enhancement (`processing/enhancement.py`)**:
   - **Contrast Stretching** (2nd–98th percentile normalization) and **CLAHE** (Contrast Limited Adaptive Histogram Equalization) with side-by-side comparison and intensity histogram plots.
3. **Edge Detection & Candidate Extraction (`processing/edge_detection.py`)**:
   - Computes and compares **Canny Edge Detection**, **Sobel Gradient Magnitude & Binary Thresholding**, and **Inverted Adaptive Thresholding (`ADAPTIVE_THRESH_GAUSSIAN_C`)**.
4. **Segmentation & Morphology (`processing/segmentation.py`)**:
   - Elliptical **Morphological Opening** and **Morphological Closing** (with closing-first ordering for thin Canny/Sobel edge maps), SciPy **`binary_fill_holes`**, and **8-connected component analysis** filtered by configurable minimum/maximum area thresholds.
5. **Feature Extraction (`processing/feature_extraction.py`)**:
   - Extracts **Area**, **Perimeter**, **Aspect Ratio**, **Edge Density**, **Bounding Box (`x, y, w, h`)**, **Circularity**, **Solidity**, **Extent**, and **PCA Major-Axis Orientation**.
   - Categorizes regions into approximate candidate labels: *Longitudinal Crack-like Candidate*, *Transverse Crack-like Candidate*, *Irregular Crack-like Candidate*, and *Pothole-like Candidate*.

---

## SQLite Database Design & B-Tree Indexing

### Relational Schema (`database/schema.sql`)
- **`road_images`** (`image_id` PK, `image_name`, `image_path`, `upload_date`, `image_width`, `image_height`)
- **`detection_results`** (`result_id` PK, `image_id` FK -> `road_images.image_id ON DELETE CASCADE`, `defect_type`, `area`, `perimeter`, `aspect_ratio`, `edge_density`, `processing_time`, `detection_date`, plus bounding box & method metadata)
- Foreign key enforcement (`PRAGMA foreign_keys = ON;`) and parameterized `?` queries are enforced across all operations.

### B-Tree Indexing & Performance Verification
Explicit B-Tree indexes are defined on frequently queried columns:
```sql
CREATE INDEX IF NOT EXISTS idx_detection_defect_type ON detection_results(defect_type);
CREATE INDEX IF NOT EXISTS idx_detection_image_id ON detection_results(image_id);
CREATE INDEX IF NOT EXISTS idx_detection_date ON detection_results(detection_date);
```
In the **Database Indexing Demonstration** tab:
- Inspect active index DDL statements and live `EXPLAIN QUERY PLAN` output (`SEARCH detection_results USING INDEX ...` vs. `SCAN detection_results`).
- Run a repeatable, isolated benchmark (10,000–80,000 rows) comparing identical unindexed table scans against B-Tree indexed queries using actual `time.perf_counter()` measurements.

---

## University Instructor Demonstration Guide

1. **Home Dashboard**: Show persisted totals (`road_images`, `detection_results`, crack-like vs. pothole-like counts) and recent processing history.
2. **Upload and Process Image**: Select a built-in sample (e.g., `sample_mixed_road_damage.jpg`) or upload a road photo, adjust DIP settings, and click **Run DIP Pipeline & Save to SQLite**.
3. **Image Processing Results**: Walk through all 6 stages (Original -> Grayscale -> Enhanced -> Edge/Threshold -> Segmented -> Annotated), plus CLAHE vs. Contrast Stretching histograms and Canny vs. Sobel vs. Adaptive Threshold comparisons.
4. **Extracted Features**: Show measured shape/edge features and the CSV export.
5. **Database Records**: Filter stored detections by defect type, image, or date range; inspect saved images; demonstrate cascading delete if desired; and restart Streamlit (`Ctrl+C`, then `py -m streamlit run app.py`) to verify persistence.
6. **Database Indexing Demonstration**: Show `CREATE INDEX` statements, run live `EXPLAIN QUERY PLAN`, and execute the repeatable B-Tree benchmark to observe measured query speedups.
7. **Performance Evaluation**: Verify **IoU**, **Precision**, **Recall**, **F1-score** (against sample or uploaded ground-truth masks), **PSNR/MSE/SSIM** (against reference images), and the 6-combination filter/edge comparison table.
