"""
Road Damage Detection and Analysis System
Classical Digital Image Processing + SQLite Relational Database & B-Tree Indexing
"""

from __future__ import annotations

import uuid
from datetime import date, datetime
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from database.db_manager import DatabaseError, DatabaseManager
from processing.evaluation import (
    compute_image_quality_metrics,
    compute_segmentation_metrics,
    evaluate_method_comparisons,
)
from processing.pipeline import PipelineConfig, run_damage_detection_pipeline
from utils.image_utils import (
    OUTPUTS_DIR,
    SAMPLES_DIR,
    UPLOADS_DIR,
    bgr_to_rgb,
    create_histogram_figure,
    create_stage_comparison_figure,
    decode_image_bytes,
    ensure_directories,
    load_image_bgr,
    resolve_project_path,
    save_image_bgr,
    to_relative_path,
)
from utils.sample_generator import generate_sample_dataset

st.set_page_config(
    page_title="Road Damage Detection & Analysis System",
    page_icon="🛣️",
    layout="wide",
    initial_sidebar_state="expanded",
)

NAV_SECTIONS = [
    "1. Home Dashboard",
    "2. Upload and Process Image",
    "3. Image Processing Results",
    "4. Extracted Features",
    "5. Database Records",
    "6. Database Indexing Demonstration",
    "7. Performance Evaluation",
    "8. About Project",
]


@st.cache_resource
def get_db_manager() -> DatabaseManager:
    """Initialize directories, sample assets, and the persistent SQLite DatabaseManager."""
    ensure_directories()
    generate_sample_dataset(force=False)
    return DatabaseManager()


def _init_session_state() -> None:
    if "active_result" not in st.session_state:
        st.session_state.active_result = None
    if "active_image_name" not in st.session_state:
        st.session_state.active_image_name = None
    if "active_image_id" not in st.session_state:
        st.session_state.active_image_id = None
    if "active_sample_key" not in st.session_state:
        st.session_state.active_sample_key = None
    if "benchmark_output" not in st.session_state:
        st.session_state.benchmark_output = None


def _get_sample_catalog() -> dict[str, dict[str, str]]:
    items = generate_sample_dataset(force=False)
    return {item["name"]: item for item in items}


def _process_and_persist(
    db: DatabaseManager,
    image_bgr: np.ndarray,
    image_name: str,
    config: PipelineConfig,
    sample_key: str | None = None,
) -> None:
    """Save uploaded image, run DIP pipeline, save output overlay, and persist to SQLite."""
    unique_prefix = datetime.now().strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:6]
    safe_stem = Path(image_name).stem.replace(" ", "_")
    ext = Path(image_name).suffix.lower() or ".png"
    if ext not in (".jpg", ".jpeg", ".png"):
        ext = ".png"

    upload_dest = UPLOADS_DIR / f"{unique_prefix}_{safe_stem}{ext}"
    save_image_bgr(image_bgr, upload_dest)

    result = run_damage_detection_pipeline(image_bgr, config)

    output_dest = OUTPUTS_DIR / f"{unique_prefix}_{safe_stem}_annotated.png"
    save_image_bgr(result["annotated_bgr"], output_dest)

    orig_h, orig_w = image_bgr.shape[:2]
    image_id = db.insert_road_image(
        image_name=image_name,
        image_path=to_relative_path(upload_dest),
        image_width=orig_w,
        image_height=orig_h,
    )

    if result["candidates"]:
        db.insert_detection_results(
            image_id=image_id,
            detections=result["candidates"],
            processing_time=result["timings_sec"]["total"],
            filter_method=config.filter_method,
            enhancement_method=config.enhancement_method,
            edge_method=config.edge_method,
            output_image_path=to_relative_path(output_dest),
        )

    st.session_state.active_result = result
    st.session_state.active_image_name = image_name
    st.session_state.active_image_id = image_id
    st.session_state.active_sample_key = sample_key


def _render_sidebar_navigation(db: DatabaseManager) -> str:
    st.sidebar.title("Navigation")
    section = st.sidebar.radio("Go to section", NAV_SECTIONS, label_visibility="collapsed")

    st.sidebar.divider()
    try:
        summary = db.get_dashboard_summary()
        st.sidebar.caption("Database Snapshot (Persistent SQLite)")
        col_a, col_b = st.sidebar.columns(2)
        col_a.metric("Images", summary["total_images"])
        col_b.metric("Candidates", summary["total_candidates"])
    except DatabaseError as exc:
        st.sidebar.error(f"DB Error: {exc}")

    if st.session_state.active_image_name:
        st.sidebar.info(
            f"Active Image: **{st.session_state.active_image_name}** "
            f"(ID #{st.session_state.active_image_id})"
        )
    else:
        st.sidebar.caption("No active image in session yet. Process one in Section 2.")

    return section


# ----------------------------------------------------------------------
# Section 1: Home Dashboard
# ----------------------------------------------------------------------
def render_home_dashboard(db: DatabaseManager) -> None:
    st.title("Road Damage Detection & Analysis System")
    st.caption(
        "Classical Digital Image Processing (OpenCV, NumPy, SciPy) integrated with "
        "SQLite Relational Modeling & B-Tree Indexing"
    )

    st.info(
        "**Academic Scope Notice:** This application uses classical Digital Image Processing "
        "(spatial filtering, CLAHE / contrast stretching, Canny/Sobel/adaptive thresholding, "
        "morphological operations, and connected-component geometry) rather than deep learning. "
        "Detected regions are **candidate** road defects and are not guaranteed ground-truth classifications."
    )

    summary = db.get_dashboard_summary()

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Uploaded Road Images", summary["total_images"])
    c2.metric("Total Candidate Regions", summary["total_candidates"])
    c3.metric("Crack-like Candidates", summary["crack_candidates"])
    c4.metric("Pothole-like Candidates", summary["pothole_candidates"])
    c5.metric("Avg Processing Time", f"{summary['avg_processing_time'] * 1000:.1f} ms")

    st.divider()
    left, right = st.columns([1.1, 1.4])

    with left:
        st.subheader("Candidate Breakdown by Type")
        if summary["defect_breakdown"]:
            df_break = pd.DataFrame(summary["defect_breakdown"])
            st.dataframe(df_break, width="stretch", hide_index=True)

            fig, ax = plt.subplots(figsize=(6, 3.2), dpi=110)
            ax.barh(df_break["defect_type"], df_break["count"], color="#2b6cb0")
            ax.set_xlabel("Candidate Count")
            ax.set_title("Detected Candidate Regions by Category", fontsize=10, fontweight="bold")
            ax.grid(axis="x", alpha=0.25, linestyle="--")
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)
        else:
            st.warning(
                "No detection records stored yet. Visit **Upload and Process Image** "
                "(or seed sample records in **Database Records**) to populate the dashboard."
            )

    with right:
        st.subheader("Recent Processing History")
        if summary["recent_history"]:
            df_hist = pd.DataFrame(summary["recent_history"])
            st.dataframe(df_hist, width="stretch", hide_index=True)
        else:
            st.info("No images have been processed yet.")

    st.divider()
    st.subheader("Pipeline Architecture Overview")
    col1, col2 = st.columns(2)
    with col1:
        st.markdown(
            """
            **Digital Image Processing Pipeline**
            1. **Preprocessing:** Aspect-preserving resize, BGR-to-grayscale, Gaussian or Median denoising.
            2. **Enhancement:** Contrast Stretching and CLAHE to amplify dark crack/pothole contrast.
            3. **Edge & Threshold Extraction:** Canny, Sobel gradient magnitude, and local Adaptive Thresholding.
            4. **Segmentation:** Elliptical morphological opening/closing, hole filling, and connected-component filtering.
            5. **Feature Extraction:** Area, perimeter, aspect ratio, circularity, solidity, edge density, and PCA orientation.
            """
        )
    with col2:
        st.markdown(
            """
            **Advanced Database Management (SQLite)**
            1. **Relational Schema:** `road_images` (1) -> (N) `detection_results` with `FOREIGN KEY ... ON DELETE CASCADE`.
            2. **B-Tree Indexing:** Explicit indexes on `defect_type`, `image_id`, and `detection_date`.
            3. **Query Plan Verification:** Live `EXPLAIN QUERY PLAN` inspection showing index usage vs. table scans.
            4. **Repeatable Benchmarks:** Measured latency comparison between unindexed scans and B-Tree index searches.
            5. **Persistence:** All uploads, outputs, and SQLite records persist across restarts via relative paths.
            """
        )


# ----------------------------------------------------------------------
# Section 2: Upload and Process Image
# ----------------------------------------------------------------------
def render_upload_and_process(db: DatabaseManager) -> None:
    st.title("Upload and Process Road Surface Image")
    st.markdown(
        "Upload a JPG, JPEG, or PNG road photograph—or pick one of the built-in sample images—"
        "configure classical DIP parameters, and save the results to SQLite."
    )

    sample_catalog = _get_sample_catalog()
    source_tab, sample_tab = st.tabs(["Upload Custom Image", "Use Built-in Sample Image"])

    selected_bgr: np.ndarray | None = None
    selected_name: str | None = None
    selected_sample_key: str | None = None

    with source_tab:
        uploaded = st.file_uploader(
            "Choose a road surface photograph",
            type=["jpg", "jpeg", "png"],
            help="Supported formats: JPG, JPEG, PNG. Original image is preserved in uploads/.",
        )
        if uploaded is not None:
            try:
                selected_bgr = decode_image_bytes(uploaded.getvalue())
                selected_name = uploaded.name
                selected_sample_key = None
            except ValueError as exc:
                st.error(str(exc))

    with sample_tab:
        sample_names = list(sample_catalog.keys())
        chosen_sample = st.selectbox(
            "Select a sample road surface image (includes ground-truth mask & clean reference for evaluation)",
            sample_names,
        )
        if st.button("Load Selected Sample Preview", key="preview_sample_btn"):
            st.session_state["chosen_sample_preview"] = chosen_sample

        active_sample_choice = st.session_state.get("chosen_sample_preview", chosen_sample)
        if selected_bgr is None and active_sample_choice in sample_catalog:
            selected_bgr = load_image_bgr(sample_catalog[active_sample_choice]["image_path"])
            selected_name = active_sample_choice
            selected_sample_key = active_sample_choice

    st.divider()
    st.subheader("DIP Pipeline Configuration")

    col_p1, col_p2, col_p3, col_p4 = st.columns(4)
    with col_p1:
        st.markdown("**1. Preprocessing**")
        max_dim = st.number_input("Max Dimension (px)", min_value=256, max_value=2000, value=800, step=64)
        filter_method = st.selectbox("Noise Filter", ["Gaussian", "Median", "None"], index=0)
        kernel_size = st.slider("Filter Kernel Size", min_value=3, max_value=15, value=5, step=2)

    with col_p2:
        st.markdown("**2. Enhancement**")
        enh_method = st.selectbox(
            "Enhancement Method",
            ["CLAHE", "Contrast Stretching", "Stretch + CLAHE", "None"],
            index=0,
        )
        clahe_clip = st.slider("CLAHE Clip Limit", min_value=0.5, max_value=6.0, value=2.0, step=0.5)
        clahe_grid = st.slider("CLAHE Tile Grid", min_value=4, max_value=16, value=8, step=2)

    with col_p3:
        st.markdown("**3. Edge / Candidate Map**")
        edge_method = st.selectbox(
            "Primary Method",
            ["Combined", "Adaptive Threshold", "Canny", "Sobel"],
            index=0,
            help="Combined fuses Adaptive Thresholding with broad-scale gradient texture & road-marking suppression.",
        )
        if edge_method in ("Canny", "Combined"):
            canny_low = st.slider("Canny Low", 10, 150, 55, 5)
            canny_high = st.slider("Canny High", 50, 250, 150, 5)
        else:
            canny_low, canny_high = 55, 150

        if edge_method == "Sobel":
            sobel_thresh = st.slider("Sobel Magnitude Threshold", 20, 200, 85, 5)
        else:
            sobel_thresh = 85

        if edge_method in ("Adaptive Threshold", "Combined"):
            adaptive_block = st.slider("Adaptive Block Size", 15, 201, 141, 2)
            adaptive_c = st.slider("Adaptive C Offset", 4, 45, 23, 1)
        else:
            adaptive_block, adaptive_c = 141, 23

    with col_p4:
        st.markdown("**4. Morphology & Filtering**")
        open_k = st.slider("Morph Open Kernel", 1, 11, 5, 2)
        close_k = st.slider("Morph Close Kernel", 1, 15, 9, 2)
        min_area = st.number_input("Min Candidate Area (px)", min_value=20, max_value=5000, value=220, step=20)
        min_dark_contrast = st.slider(
            "Min Dark Contrast (px intensity)",
            min_value=0,
            max_value=120,
            value=58,
            step=2,
            help="Suppresses low-contrast background pavement shadows and texture noise.",
        )
        min_aspect_crack = st.slider("Crack Aspect Ratio Threshold", 1.5, 5.0, 2.2, 0.1)

    config = PipelineConfig(
        max_dimension=int(max_dim),
        filter_method=filter_method,
        filter_kernel_size=int(kernel_size),
        enhancement_method=enh_method,
        clahe_clip_limit=float(clahe_clip),
        clahe_tile_grid=int(clahe_grid),
        edge_method=edge_method,
        canny_low=int(canny_low),
        canny_high=int(canny_high),
        sobel_threshold=int(sobel_thresh),
        adaptive_block_size=int(adaptive_block),
        adaptive_c=int(adaptive_c),
        open_kernel_size=int(open_k),
        close_kernel_size=int(close_k),
        min_area=int(min_area),
        min_dark_contrast=float(min_dark_contrast),
        min_aspect_crack=float(min_aspect_crack),
    )

    if selected_bgr is not None and selected_name is not None:
        st.divider()
        preview_col, action_col = st.columns([1.4, 1.0])
        with preview_col:
            h, w = selected_bgr.shape[:2]
            st.image(
                bgr_to_rgb(selected_bgr),
                caption=f"Input Preview: {selected_name} ({w} x {h} px)",
                width="stretch",
            )
        with action_col:
            st.markdown("### Ready to Analyze")
            st.write(f"- **Filename:** `{selected_name}`")
            st.write(f"- **Original Dimensions:** `{w} x {h}`")
            st.write(f"- **Filter / Enhancement:** `{filter_method}` / `{enh_method}`")
            st.write(f"- **Primary Extractor:** `{edge_method}`")

            if st.button("Run DIP Pipeline & Save to SQLite", type="primary", width="stretch"):
                try:
                    with st.spinner("Running classical DIP pipeline and storing records..."):
                        _process_and_persist(
                            db=db,
                            image_bgr=selected_bgr,
                            image_name=selected_name,
                            config=config,
                            sample_key=selected_sample_key,
                        )
                    res = st.session_state.active_result
                    st.success(
                        f"Processed **{selected_name}** in **{res['timings_sec']['total'] * 1000:.1f} ms**. "
                        f"Detected **{len(res['candidates'])}** candidate region(s) and saved to SQLite "
                        f"(Image ID #{st.session_state.active_image_id}). "
                        f"Open **Image Processing Results** or **Extracted Features** to inspect!"
                    )
                except (ValueError, IOError, DatabaseError) as exc:
                    st.error(f"Processing failed: {exc}")


# ----------------------------------------------------------------------
# Section 3: Image Processing Results
# ----------------------------------------------------------------------
def render_processing_results(db: DatabaseManager) -> None:
    st.title("Image Processing Results")

    # Allow reloading any previously stored image from SQLite
    stored_images = db.get_all_images()
    if stored_images:
        with st.expander("Load a previously processed image from SQLite database", expanded=False):
            options = {
                f"#{img['image_id']} - {img['image_name']} ({img['upload_date']})": img
                for img in stored_images
            }
            chosen_label = st.selectbox("Stored road_images record", list(options.keys()))
            if st.button("Re-run Pipeline on Selected Stored Image"):
                rec = options[chosen_label]
                try:
                    img_bgr = load_image_bgr(rec["image_path"])
                    cfg = PipelineConfig()
                    res = run_damage_detection_pipeline(img_bgr, cfg)
                    st.session_state.active_result = res
                    st.session_state.active_image_name = rec["image_name"]
                    st.session_state.active_image_id = rec["image_id"]
                    st.session_state.active_sample_key = (
                        rec["image_name"] if rec["image_name"] in _get_sample_catalog() else None
                    )
                    st.success(f"Loaded and processed Image ID #{rec['image_id']} ({rec['image_name']}).")
                except Exception as exc:
                    st.error(f"Could not load stored image: {exc}")

    res = st.session_state.active_result
    if res is None:
        st.info("No active processed image yet. Upload or choose a sample image in **Upload and Process Image**.")
        return

    st.caption(
        f"Showing results for **{st.session_state.active_image_name}** "
        f"(Original: {res['original_shape'][1]}x{res['original_shape'][0]} | "
        f"Processed: {res['processed_shape'][1]}x{res['processed_shape'][0]} | "
        f"Total Time: {res['timings_sec']['total'] * 1000:.2f} ms)"
    )

    # 6 Core Stages Grid
    st.subheader("1. Six-Stage Classical DIP Pipeline Output")
    r1c1, r1c2, r1c3 = st.columns(3)
    r1c1.image(bgr_to_rgb(res["resized_bgr"]), caption="1. Original Road Image", width="stretch")
    r1c2.image(res["gray"], caption=f"2. Grayscale ({res['config']['filter_method']} filtered next)", width="stretch")
    r1c3.image(
        res["enhanced"],
        caption=f"3. Enhanced ({res['config']['enhancement_method']}) | Std: {res['contrast_std_before']:.1f} -> {res['contrast_std_after']:.1f}",
        width="stretch",
    )

    r2c1, r2c2, r2c3 = st.columns(3)
    r2c1.image(
        res["edge_map"],
        caption=f"4. Edge / Candidate Map ({res['config']['edge_method']})",
        width="stretch",
    )
    r2c2.image(
        res["segmented_mask"],
        caption=f"5. Segmented Mask ({len(res['candidates'])} kept, {res['filtered_out_count']} noise blobs filtered)",
        width="stretch",
    )
    r2c3.image(
        bgr_to_rgb(res["annotated_bgr"]),
        caption="6. Final Highlighted Candidate Detections",
        width="stretch",
    )

    st.divider()
    st.subheader("2. Enhancement Comparison & Histogram Analysis")
    eh1, eh2, eh3 = st.columns(3)
    eh1.image(res["gray"], caption="Original Grayscale", width="stretch")
    eh2.image(res["stretch_preview"], caption="Contrast Stretching", width="stretch")
    eh3.image(res["clahe_preview"], caption="CLAHE Enhancement", width="stretch")

    hist_fig = create_histogram_figure(res["gray"], res["enhanced"])
    st.pyplot(hist_fig)
    plt.close(hist_fig)

    st.divider()
    st.subheader("3. Edge Detection & Thresholding Method Comparison")
    ed1, ed2, ed3, ed4 = st.columns(4)
    ed1.image(res["canny_map"], caption="Canny Edge Detector", width="stretch")
    ed2.image(res["sobel_magnitude"], caption="Sobel Gradient Magnitude", width="stretch")
    ed3.image(res["sobel_binary"], caption="Sobel Binary Threshold", width="stretch")
    ed4.image(res["adaptive_map"], caption="Adaptive Threshold (INV)", width="stretch")

    st.divider()
    st.subheader("4. Stage Timing Breakdown & Summary Export")
    timings_df = pd.DataFrame(
        [
            {"Stage": k.replace("_", " ").title(), "Time (ms)": round(v * 1000.0, 2)}
            for k, v in res["timings_sec"].items()
        ]
    )
    st.dataframe(timings_df, width="stretch", hide_index=True)
    stage_sum_ms = sum(v * 1000.0 for k, v in res["timings_sec"].items() if k != "total")
    st.caption(
        f"Sum of the 6 measured stages: **{stage_sum_ms:.2f} ms** | "
        f"Reported Total: **{res['timings_sec']['total'] * 1000.0:.2f} ms**"
    )

    summary_fig = create_stage_comparison_figure(res)
    summary_path = OUTPUTS_DIR / "latest_6stage_summary.png"
    summary_fig.savefig(summary_path, bbox_inches="tight")
    plt.close(summary_fig)

    if summary_path.exists():
        st.download_button(
            label="Download 6-Stage Summary Figure (PNG)",
            data=summary_path.read_bytes(),
            file_name=f"{Path(st.session_state.active_image_name or 'road').stem}_6stage_summary.png",
            mime="image/png",
        )


# ----------------------------------------------------------------------
# Section 4: Extracted Features
# ----------------------------------------------------------------------
def render_extracted_features() -> None:
    st.title("Extracted Candidate Region Features")

    res = st.session_state.active_result
    if res is None:
        st.info("No active processed image. Process an image in **Upload and Process Image** first.")
        return

    candidates = res["candidates"]
    st.caption(
        f"Image: **{st.session_state.active_image_name}** | "
        f"Raw connected components: **{res['raw_component_count']}** | "
        f"Retained candidates: **{len(candidates)}** | "
        f"Filtered out as noise: **{res['filtered_out_count']}**"
    )

    st.info(
        "Categories below are **approximate candidate classifications** derived from geometric rules "
        "(aspect ratio, circularity, solidity, area, and PCA orientation angle)."
    )

    if not candidates:
        st.warning("No candidate damaged regions passed the configured area and morphology thresholds.")
        return

    df = pd.DataFrame(candidates)
    display_df = df.drop(columns=[c for c in ("rot_box_points", "use_rotated_box") if c in df.columns])
    st.dataframe(display_df, width="stretch", hide_index=True)

    csv_bytes = display_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="Export Extracted Features as CSV",
        data=csv_bytes,
        file_name=f"{Path(st.session_state.active_image_name or 'features').stem}_features.csv",
        mime="text/csv",
    )

    st.divider()
    col_left, col_right = st.columns(2)
    with col_left:
        st.subheader("Feature Summary by Candidate Category")
        grouped = (
            df.groupby("defect_type", as_index=False)
            .agg(
                count=("candidate_id", "count"),
                mean_area=("area", "mean"),
                mean_aspect_ratio=("aspect_ratio", "mean"),
                mean_edge_density=("edge_density", "mean"),
            )
            .round(3)
        )
        st.dataframe(grouped, width="stretch", hide_index=True)

    with col_right:
        st.subheader("Area vs. Aspect Ratio Distribution")
        fig, ax = plt.subplots(figsize=(6.2, 3.8), dpi=110)
        for d_type, grp in df.groupby("defect_type"):
            ax.scatter(grp["aspect_ratio"], grp["area"], label=d_type, s=65, alpha=0.85)
        ax.set_xlabel("Aspect Ratio (max(w,h) / min(w,h))")
        ax.set_ylabel("Area (px^2)")
        ax.set_title("Geometric Feature Separation of Candidate Regions", fontsize=10, fontweight="bold")
        ax.grid(alpha=0.25, linestyle="--")
        ax.legend(fontsize=7.5)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)


# ----------------------------------------------------------------------
# Section 5: Database Records
# ----------------------------------------------------------------------
def render_database_records(db: DatabaseManager) -> None:
    st.title("SQLite Database Records & Management")

    summary = db.get_dashboard_summary()
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Total Uploaded Images", summary["total_images"])
    k2.metric("Total Candidate Regions", summary["total_candidates"])
    k3.metric("Crack-like Candidates", summary["crack_candidates"])
    k4.metric("Pothole-like Candidates", summary["pothole_candidates"])

    # Convenient quick-seed button for instructors/demo if database has few rows
    with st.expander("Batch Process Built-in Sample Images into Database", expanded=False):
        st.write(
            "Use this to populate `road_images` and `detection_results` with all 4 built-in "
            "sample road images using the default DIP configuration."
        )
        if st.button("Process & Store All 4 Sample Images"):
            catalog = _get_sample_catalog()
            cfg = PipelineConfig()
            for name, info in catalog.items():
                bgr = load_image_bgr(info["image_path"])
                _process_and_persist(db, bgr, name, cfg, sample_key=name)
            st.success("All 4 sample images processed and persisted to SQLite!")
            st.rerun()

    st.divider()
    st.subheader("Search & Filter Detection Records (Parameterized SQL)")

    f1, f2, f3, f4 = st.columns(4)
    distinct_types = db.get_distinct_defect_types()
    type_options = ["All", "All Crack-like"] + distinct_types
    with f1:
        selected_type = st.selectbox("Defect Type", type_options)

    images = db.get_all_images()
    img_map = {"All Images": None}
    for img in images:
        img_map[f"#{img['image_id']} - {img['image_name']}"] = img["image_id"]
    with f2:
        selected_img_label = st.selectbox("Filter by Road Image", list(img_map.keys()))
        selected_img_id = img_map[selected_img_label]

    with f3:
        use_date_filter = st.checkbox("Filter by Detection Date Range", value=False)
        start_d = st.date_input("Start Date", value=date.today(), disabled=not use_date_filter)
    with f4:
        end_d = st.date_input("End Date", value=date.today(), disabled=not use_date_filter)
        min_area_filter = st.number_input("Min Area (px^2)", min_value=0.0, value=0.0, step=50.0)

    filtered_rows = db.search_detections(
        defect_type=selected_type,
        start_date=start_d.strftime("%Y-%m-%d") if use_date_filter else None,
        end_date=end_d.strftime("%Y-%m-%d") if use_date_filter else None,
        image_id=selected_img_id,
        min_area=min_area_filter if min_area_filter > 0 else None,
    )

    st.write(f"Matching detection records: **{len(filtered_rows)}**")
    if filtered_rows:
        df_det = pd.DataFrame(filtered_rows)
        display_cols = [
            "result_id",
            "image_id",
            "image_name",
            "defect_type",
            "confidence",
            "area",
            "perimeter",
            "aspect_ratio",
            "edge_density",
            "circularity",
            "solidity",
            "processing_time",
            "filter_method",
            "edge_method",
            "detection_date",
        ]
        cols_present = [c for c in display_cols if c in df_det.columns]
        st.dataframe(df_det[cols_present], width="stretch", hide_index=True)
    else:
        st.info("No detection records match the current filter criteria.")

    st.divider()
    st.subheader("Inspect Stored Images & Associated Detections")
    if images:
        df_imgs = pd.DataFrame(images)
        st.dataframe(df_imgs, width="stretch", hide_index=True)

        inspect_map = {f"#{img['image_id']} - {img['image_name']}": img for img in images}
        chosen_inspect = st.selectbox("Select image to inspect or delete", list(inspect_map.keys()))
        chosen_rec = inspect_map[chosen_inspect]

        c_orig, c_out = st.columns(2)
        orig_abs = resolve_project_path(chosen_rec["image_path"])
        if orig_abs.exists():
            c_orig.image(
                bgr_to_rgb(load_image_bgr(orig_abs)),
                caption=f"Stored Original: {chosen_rec['image_path']}",
                width="stretch",
            )
        else:
            c_orig.warning(f"File not found: {chosen_rec['image_path']}")

        out_rel = chosen_rec.get("output_image_path") or ""
        if out_rel and resolve_project_path(out_rel).exists():
            c_out.image(
                bgr_to_rgb(load_image_bgr(out_rel)),
                caption=f"Saved Annotated Output: {out_rel}",
                width="stretch",
            )
        else:
            c_out.info("No annotated output saved (0 candidates detected or output file missing).")

        img_detections = db.get_detections_by_image(chosen_rec["image_id"])
        if img_detections:
            st.dataframe(pd.DataFrame(img_detections), width="stretch", hide_index=True)

        if st.button(f"Delete Image #{chosen_rec['image_id']} (CASCADE deletes child detections)"):
            deleted = db.delete_image(chosen_rec["image_id"])
            if deleted:
                st.success(f"Deleted Image ID #{chosen_rec['image_id']} and its linked detection records.")
                st.rerun()
    else:
        st.info("No images recorded in `road_images` yet.")


# ----------------------------------------------------------------------
# Section 6: Database Indexing Demonstration
# ----------------------------------------------------------------------
def render_indexing_demo(db: DatabaseManager) -> None:
    st.title("Advanced Database Concept: SQLite B-Tree Indexing")
    st.markdown(
        "This section demonstrates how **B-Tree indexes** accelerate query execution on "
        "`detection_results` (`defect_type`, `image_id`, and `detection_date`) using "
        "`EXPLAIN QUERY PLAN` and repeatable, measured execution benchmarks."
    )

    st.subheader("1. Active B-Tree Indexes & DDL Statements")
    indexes = db.get_schema_indexes()
    if indexes:
        st.dataframe(pd.DataFrame(indexes), width="stretch", hide_index=True)
    else:
        st.warning("No explicit indexes found.")

    st.code(
        """CREATE INDEX IF NOT EXISTS idx_detection_defect_type ON detection_results(defect_type);
CREATE INDEX IF NOT EXISTS idx_detection_image_id ON detection_results(image_id);
CREATE INDEX IF NOT EXISTS idx_detection_date ON detection_results(detection_date);""",
        language="sql",
    )

    st.divider()
    st.subheader("2. Live EXPLAIN QUERY PLAN on Active Database")
    plan_choice = st.selectbox(
        "Select a query to inspect with SQLite EXPLAIN QUERY PLAN",
        [
            "Search by defect_type (uses idx_detection_defect_type)",
            "Search by image_id (uses idx_detection_image_id)",
            "Range filter by detection_date (uses idx_detection_date)",
            "Full table scan without indexed WHERE clause (baseline)",
        ],
    )

    if plan_choice.startswith("Search by defect_type"):
        test_sql = "SELECT result_id, image_id, area FROM detection_results WHERE defect_type = ?;"
        test_params = ("Pothole-like Candidate",)
    elif plan_choice.startswith("Search by image_id"):
        test_sql = "SELECT result_id, defect_type, area FROM detection_results WHERE image_id = ?;"
        test_params = (1,)
    elif plan_choice.startswith("Range filter"):
        test_sql = (
            "SELECT result_id, image_id, defect_type FROM detection_results "
            "WHERE detection_date BETWEEN ? AND ?;"
        )
        test_params = ("2026-01-01 00:00:00", "2026-12-31 23:59:59")
    else:
        test_sql = "SELECT result_id, image_id, area FROM detection_results WHERE area > ?;"
        test_params = (500.0,)

    st.code(test_sql, language="sql")
    plan_rows = db.explain_query_plan(test_sql, test_params)
    st.dataframe(pd.DataFrame(plan_rows), width="stretch", hide_index=True)

    st.divider()
    st.subheader("3. Repeatable Performance Benchmark: With vs. Without B-Tree Indexing")
    st.write(
        "Because small tables (< 100 rows) fit in a single SQLite page, B-Tree indexing benefits "
        "become clearly observable at scale. This benchmark creates an **isolated temporary SQLite "
        "database** with identical unindexed and B-Tree indexed tables, executes identical queries "
        "across multiple trials, and displays **actual measured** timings and query plans."
    )

    b1, b2, b3 = st.columns([1, 1, 1])
    num_rows = b1.selectbox("Synthetic Rows in Benchmark Table", [10000, 40000, 80000], index=1)
    trials = b2.slider("Measured Trials per Query", min_value=3, max_value=15, value=5)
    run_bench = b3.button("Run Indexing Benchmark", type="primary", width="stretch")

    if run_bench:
        with st.spinner(f"Populating {num_rows:,} rows and running {trials} timed trials..."):
            st.session_state.benchmark_output = DatabaseManager.run_indexing_benchmark(
                num_rows=int(num_rows),
                trials=int(trials),
            )

    bench = st.session_state.benchmark_output
    if bench is not None:
        m1, m2, m3 = st.columns(3)
        m1.metric("Benchmark Rows", f"{bench['num_rows']:,}")
        m2.metric("Trials per Query", bench["trials"])
        m3.metric("Index Creation Time", f"{bench['index_build_ms']:.2f} ms")

        df_bench = pd.DataFrame(bench["benchmarks"])
        st.dataframe(df_bench, width="stretch", hide_index=True)

        fig, ax = plt.subplots(figsize=(8.2, 3.6), dpi=110)
        x = np.arange(len(df_bench))
        width = 0.35
        ax.bar(x - width / 2, df_bench["no_index_avg_ms"], width, label="Without Index (Table Scan)", color="#c53030")
        ax.bar(x + width / 2, df_bench["indexed_avg_ms"], width, label="With B-Tree Index", color="#2f855a")
        ax.set_xticks(x)
        ax.set_xticklabels(df_bench["indexed_column"])
        ax.set_ylabel("Avg Execution Time (ms)")
        ax.set_title(
            f"Measured Query Latency ({bench['num_rows']:,} rows, avg of {bench['trials']} trials)",
            fontsize=10,
            fontweight="bold",
        )
        ax.grid(axis="y", alpha=0.25, linestyle="--")
        ax.legend()
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)


# ----------------------------------------------------------------------
# Section 7: Performance Evaluation
# ----------------------------------------------------------------------
def render_performance_evaluation() -> None:
    st.title("Performance Evaluation")
    st.markdown(
        "Evaluate runtime performance, compare classical filters and edge detectors, "
        "and compute quantitative metrics (**IoU, Precision, Recall, F1-score, PSNR, MSE, SSIM**) "
        "only when genuine reference masks or reference images are available."
    )

    res = st.session_state.active_result
    if res is None:
        st.info("No active processed image. Process an image in **Upload and Process Image** first.")
        return

    st.subheader("1. Processing Time Breakdown (Active Image)")
    timings_df = pd.DataFrame(
        [
            {"Pipeline Stage": k.replace("_", " ").title(), "Elapsed (ms)": round(v * 1000.0, 2)}
            for k, v in res["timings_sec"].items()
        ]
    )
    st.dataframe(timings_df, width="stretch", hide_index=True)

    st.divider()
    st.subheader("2. Ground-Truth Segmentation & Enhancement Reference Inputs")
    sample_catalog = _get_sample_catalog()
    active_sample = st.session_state.active_sample_key

    gt_mask: np.ndarray | None = None
    ref_img: np.ndarray | None = None

    c_gt, c_ref = st.columns(2)
    with c_gt:
        st.markdown("**Manually Annotated Binary Mask (for IoU / Precision / Recall / F1)**")
        use_sample_gt = False
        if active_sample and active_sample in sample_catalog:
            use_sample_gt = st.checkbox(
                f"Use built-in reference mask for {active_sample}",
                value=True,
            )
        uploaded_gt = st.file_uploader(
            "Or upload a binary ground-truth mask (PNG/JPG)",
            type=["png", "jpg", "jpeg"],
            key="gt_mask_uploader",
        )
        if uploaded_gt is not None:
            gt_mask = decode_image_bytes(uploaded_gt.getvalue(), grayscale=True)
        elif use_sample_gt and active_sample in sample_catalog:
            gt_mask = load_image_bgr(sample_catalog[active_sample]["mask_path"], grayscale=True)

    with c_ref:
        st.markdown("**Reference Image (for PSNR / MSE / SSIM)**")
        use_sample_ref = False
        if active_sample and active_sample in sample_catalog:
            use_sample_ref = st.checkbox(
                f"Use built-in undamaged reference image for {active_sample}",
                value=True,
            )
        uploaded_ref = st.file_uploader(
            "Or upload a reference image (PNG/JPG)",
            type=["png", "jpg", "jpeg"],
            key="ref_img_uploader",
        )
        if uploaded_ref is not None:
            ref_img = decode_image_bytes(uploaded_ref.getvalue(), grayscale=True)
        elif use_sample_ref and active_sample in sample_catalog:
            ref_img = load_image_bgr(sample_catalog[active_sample]["ref_path"], grayscale=True)

    st.divider()
    st.subheader("3. Segmentation Accuracy Metrics (Active Configuration)")
    if gt_mask is not None:
        seg_metrics = compute_segmentation_metrics(res["segmented_mask"], gt_mask)
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("IoU (Jaccard)", f"{seg_metrics['iou']:.4f}")
        m2.metric("Precision", f"{seg_metrics['precision']:.4f}")
        m3.metric("Recall", f"{seg_metrics['recall']:.4f}")
        m4.metric("F1-Score", f"{seg_metrics['f1_score']:.4f}")

        v1, v2 = st.columns(2)
        v1.image(gt_mask, caption="Reference Ground-Truth Mask", width="stretch")
        v2.image(res["segmented_mask"], caption="DIP Segmented Candidate Mask", width="stretch")
    else:
        st.warning(
            "IoU, Precision, Recall, and F1-score are **unavailable** because no ground-truth "
            "reference mask was provided for this image. No synthetic scores are generated."
        )

    st.divider()
    st.subheader("4. Enhancement Quality Metrics (PSNR, MSE, SSIM)")
    if ref_img is not None:
        q_gray = compute_image_quality_metrics(ref_img, res["gray"])
        q_filt = compute_image_quality_metrics(ref_img, res["filtered"])
        q_enh = compute_image_quality_metrics(ref_img, res["enhanced"])
        df_q = pd.DataFrame(
            [
                {"Image Stage vs. Reference": "Original Grayscale", **q_gray},
                {"Image Stage vs. Reference": f"Filtered ({res['config']['filter_method']})", **q_filt},
                {"Image Stage vs. Reference": f"Enhanced ({res['config']['enhancement_method']})", **q_enh},
            ]
        )
        st.dataframe(df_q, width="stretch", hide_index=True)
        st.caption(
            "Note: Contrast enhancement intentionally modifies pixel intensity distribution (CLAHE / stretching), "
            "so MSE/PSNR against an unenhanced reference reflects contrast shift while SSIM captures structural preservation."
        )
    else:
        st.warning(
            "PSNR, MSE, and SSIM are **unavailable** because no reference image was provided."
        )

    st.divider()
    st.subheader("5. Filter & Edge Detection Method Comparison")
    cfg = PipelineConfig(**res["config"])
    comp_rows = evaluate_method_comparisons(
        res["original_bgr"],
        base_config=cfg,
        ground_truth_mask=gt_mask,
    )
    df_comp = pd.DataFrame(comp_rows)
    if gt_mask is None:
        df_comp = df_comp.fillna("N/A (No GT Mask)")
    st.dataframe(df_comp, width="stretch", hide_index=True)


# ----------------------------------------------------------------------
# Section 8: About Project
# ----------------------------------------------------------------------
def render_about_project() -> None:
    st.title("About This Project")
    st.markdown(
        """
        ### Road Damage Detection and Analysis System
        **Courses Demonstrated:** Digital Image Processing (DIP) & Advanced Database Management Systems

        #### 1. Classical Digital Image Processing Techniques
        - **Preprocessing:** Aspect-ratio-preserving image resizing (`cv2.INTER_AREA`), RGB-to-grayscale luminance conversion, and spatial noise filtering using **Gaussian Blur** (linear smoothing) or **Median Filtering** (order-statistic impulse noise suppression).
        - **Image Enhancement:** **Percentile Contrast Stretching** and **CLAHE** (Contrast Limited Adaptive Histogram Equalization) to expose low-contrast dark cracks and pavement depressions under uneven lighting.
        - **Edge & Candidate Extraction:** Comparison across **Canny Edge Detection**, **Sobel Gradient Magnitude**, and **Adaptive Thresholding (`THRESH_BINARY_INV`)**.
        - **Morphology & Connected Components:** Elliptical **Morphological Opening & Closing**, **SciPy hole filling (`binary_fill_holes`)**, and **8-connected component analysis** with configurable minimum/maximum area filtering.
        - **Feature Extraction & Heuristic Labeling:** Extracts **Area**, **Perimeter**, **Aspect Ratio**, **Edge Density**, **Bounding Box**, **Circularity**, **Solidity**, **Extent**, and **PCA Orientation** to categorize candidates into *Longitudinal Crack-like*, *Transverse Crack-like*, *Irregular Crack-like*, or *Pothole-like* candidates.

        #### 2. Advanced SQLite Database & B-Tree Indexing
        - **Relational Integrity:** `road_images` and `detection_results` linked via foreign key (`image_id`) with `PRAGMA foreign_keys = ON` and `ON DELETE CASCADE`.
        - **B-Tree Indexing:** Indexes created on `defect_type`, `image_id`, and `detection_date` to reduce lookup complexity from $O(N)$ sequential table scans to $O(\\log N)$ B-Tree traversals.
        - **Verification:** `EXPLAIN QUERY PLAN` and repeatable timing benchmarks demonstrate actual measured speedups.

        #### 3. Known Limitations of Classical DIP
        - Sensitive to harsh shadows, tire marks, oil stains, road lane markings, and wet reflections.
        - Heuristic geometric rules approximate candidate categories and **do not** replace calibrated semantic segmentation or supervised deep learning when ground-truth classification accuracy is required.

        #### 4. Quick Instructor Demonstration Guide
        1. Start on **Home Dashboard** to inspect persisted counts.
        2. Open **Upload and Process Image**, select a built-in sample (or upload a photo), tweak filter/edge parameters, and click **Run DIP Pipeline & Save to SQLite**.
        3. Review all 6 pipeline stages & histograms in **Image Processing Results** and inspect numerical measurements in **Extracted Features**.
        4. Open **Database Records** to filter by defect type/date and inspect cascading persistence—restart Streamlit to confirm SQLite records remain intact.
        5. Open **Database Indexing Demonstration** to view `CREATE INDEX`, `EXPLAIN QUERY PLAN`, and run the live B-Tree benchmark.
        6. Open **Performance Evaluation** to verify IoU/Precision/Recall/F1 and filter/edge comparisons.
        """
    )


def main() -> None:
    _init_session_state()
    db = get_db_manager()
    section = _render_sidebar_navigation(db)

    if section == NAV_SECTIONS[0]:
        render_home_dashboard(db)
    elif section == NAV_SECTIONS[1]:
        render_upload_and_process(db)
    elif section == NAV_SECTIONS[2]:
        render_processing_results(db)
    elif section == NAV_SECTIONS[3]:
        render_extracted_features()
    elif section == NAV_SECTIONS[4]:
        render_database_records(db)
    elif section == NAV_SECTIONS[5]:
        render_indexing_demo(db)
    elif section == NAV_SECTIONS[6]:
        render_performance_evaluation()
    else:
        render_about_project()


if __name__ == "__main__":
    main()
