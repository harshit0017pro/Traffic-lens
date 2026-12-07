"""Focused Streamlit UI for video-based traffic analysis."""

import hashlib
import json
import tempfile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st

from config import (
    ALL_RED_SECONDS,
    ANALYZE_EVERY_NTH_FRAME,
    CYCLE_LENGTH_MAX_SECONDS,
    CYCLE_LENGTH_MIN_SECONDS,
    CYCLE_LENGTH_SECONDS,
    LANE_ROI_CONFIG_PATH,
    MAX_VIDEO_FRAMES,
    MAX_GREEN_CHANGE_SECONDS,
    MAX_GREEN_SECONDS,
    MIN_GREEN_SECONDS,
    VEHICLE_CONFIDENCE,
    VEHICLE_MODEL_PATH,
    VEHICLE_WEIGHTS,
    YELLOW_SECONDS,
    YOLO_IMAGE_SIZE,
)
from detection.vehicle_detector import (
    ModelUnavailableError,
    detect_vehicles,
    load_yolo_model,
)
from dip.image_processing import preprocess_vehicle_image
from traffic_control.density import average_vehicle_counts
from traffic_control.lane_rois import (
    APPROACHES,
    assign_detections_to_lanes,
    default_lane_rois,
    draw_lane_rois,
    load_lane_rois,
    save_lane_rois,
    validate_lane_rois,
)
from traffic_control.signal_optimizer import (
    build_cycle,
    lane_signal_states,
    make_cycle_plan,
)


@st.cache_resource
def _cached_yolo_model(model_path: str):
    return load_yolo_model(model_path)


def _uploaded_video():
    upload = st.file_uploader(
        "Upload traffic video",
        type=["mp4", "avi", "mov", "mkv"],
        key="traffic_video_upload",
    )
    if upload is None:
        return None, None
    contents = upload.getvalue()
    digest = hashlib.sha256(contents).hexdigest()
    temporary = Path(st.session_state.get("traffic_video_temp", ""))
    if (
        not temporary.exists()
        or st.session_state.get("traffic_video_digest") != digest
    ):
        handle = tempfile.NamedTemporaryFile(
            delete=False, suffix=Path(upload.name).suffix
        )
        handle.write(contents)
        handle.close()
        temporary = Path(handle.name)
        st.session_state["traffic_video_temp"] = str(temporary)
        st.session_state["traffic_video_digest"] = digest
    return temporary, f"{upload.name}:{digest}"


def _get_frame(video_path: Path):
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise ValueError(f"Could not open video: {video_path}")
    success, frame = capture.read()
    fps = capture.get(cv2.CAP_PROP_FPS) or 0.0
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    capture.release()
    if not success or frame is None:
        raise ValueError("Could not read the first frame from this video.")
    duration = frame_count / fps if fps > 0 else 0.0
    return frame, fps, frame_count, duration


def _decode_rois(roi_text: str, width: int, height: int) -> dict:
    try:
        rois = json.loads(roi_text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"ROI JSON is invalid: {exc.msg}") from exc
    validate_lane_rois(rois, width, height)
    return rois


def _render_advanced_settings() -> dict:
    with st.expander("Advanced settings"):
        confidence = st.slider(
            "YOLO confidence", 0.10, 0.90, float(VEHICLE_CONFIDENCE), 0.05
        )
        sample_stride = st.number_input(
            "Analyze every Nth frame",
            min_value=1,
            value=int(ANALYZE_EVERY_NTH_FRAME),
            step=1,
        )
        max_frames = st.number_input(
            "Maximum frames to read",
            min_value=1,
            value=int(MAX_VIDEO_FRAMES),
            step=100,
        )
        image_size = st.number_input(
            "YOLO image size",
            min_value=160,
            value=int(YOLO_IMAGE_SIZE),
            step=32,
        )
        cycle_length = st.slider(
            "Target cycle length (seconds)",
            int(CYCLE_LENGTH_MIN_SECONDS),
            int(CYCLE_LENGTH_MAX_SECONDS),
            int(CYCLE_LENGTH_SECONDS),
        )
        min_green = st.number_input(
            "Minimum green (seconds)", min_value=1, value=int(MIN_GREEN_SECONDS)
        )
        max_green = st.number_input(
            "Maximum green (seconds)",
            min_value=int(min_green),
            value=max(int(min_green), int(MAX_GREEN_SECONDS)),
        )
        yellow = st.number_input(
            "Yellow (seconds)", min_value=1, value=int(YELLOW_SECONDS)
        )
        all_red = st.number_input(
            "All-red (seconds)", min_value=0, value=int(ALL_RED_SECONDS)
        )
        max_change = st.number_input(
            "Maximum green change between plans (seconds)",
            min_value=0,
            value=int(MAX_GREEN_CHANGE_SECONDS),
        )
        st.caption("Prototype vehicle weights (not researched PCU values).")
        weights = {
            vehicle: st.number_input(
                f"{vehicle.title()} weight",
                min_value=0.0,
                value=float(weight),
                step=0.1,
                key=f"vehicle_weight_{vehicle}",
            )
            for vehicle, weight in VEHICLE_WEIGHTS.items()
        }
    return {
        "confidence": confidence,
        "sample_stride": int(sample_stride),
        "max_frames": int(max_frames),
        "image_size": int(image_size),
        "cycle_length": cycle_length,
        "minimum_green": int(min_green),
        "maximum_green": int(max_green),
        "yellow_seconds": int(yellow),
        "all_red_seconds": int(all_red),
        "max_change_seconds": int(max_change),
        "vehicle_weights": weights,
    }


def _render_roi_setup(frame: np.ndarray) -> dict | None:
    height, width = frame.shape[:2]
    with st.expander("Lane ROI setup"):
        st.caption(
            "With one camera, the four regions are simulated approaches. "
            "Edit polygon coordinates as [x, y] pairs."
        )
        try:
            saved = load_lane_rois(LANE_ROI_CONFIG_PATH, width, height)
        except (ValueError, json.JSONDecodeError, OSError) as exc:
            st.warning(f"Saved ROIs could not be loaded: {exc}")
            saved = None
        defaults = saved or default_lane_rois(width, height)
        raw_rois = st.text_area(
            "Four lane polygons (JSON)",
            value=json.dumps(defaults, indent=2),
            height=220,
            key=f"traffic_rois_{width}_{height}",
        )
        try:
            rois = _decode_rois(raw_rois, width, height)
            st.image(
                cv2.cvtColor(draw_lane_rois(frame, rois), cv2.COLOR_BGR2RGB),
                caption="Lane ROI preview",
                use_container_width=True,
            )
        except ValueError as exc:
            st.error(str(exc))
            return None
        if st.button("Save lane ROIs"):
            save_lane_rois(LANE_ROI_CONFIG_PATH, rois, width, height)
            st.success(f"Saved lane ROIs to {LANE_ROI_CONFIG_PATH}")
        return rois


def _render_dip(frame: np.ndarray) -> bool:
    with st.expander("DIP preprocessing"):
        enabled = st.checkbox(
            "Apply CLAHE and Gaussian blur before YOLO",
            value=False,
            key="traffic_dip_enabled",
        )
        if enabled:
            stages = preprocess_vehicle_image(frame)
            before, after = st.columns(2)
            before.image(
                cv2.cvtColor(stages["Original"], cv2.COLOR_BGR2RGB),
                caption="Before: original",
                use_container_width=True,
            )
            after.image(
                cv2.cvtColor(stages["Gaussian blur"], cv2.COLOR_BGR2RGB),
                caption="After: CLAHE + Gaussian blur",
                use_container_width=True,
            )
    return enabled


def _analyze_video(
    video_path: Path,
    rois: dict,
    preprocess: bool,
    settings: dict,
    fps: float,
) -> dict:
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise ValueError(f"Could not open video: {video_path}")
    model = _cached_yolo_model(str(VEHICLE_MODEL_PATH))
    sampled_counts = []
    annotated_frame = None
    frames_read = 0
    sampled_frames = 0
    progress = st.progress(0)
    try:
        while frames_read < settings["max_frames"]:
            success, frame = capture.read()
            if not success:
                break
            if frames_read % settings["sample_stride"] == 0:
                detector_frame = (
                    preprocess_vehicle_image(frame)["Gaussian blur"]
                    if preprocess
                    else frame
                )
                annotated, _, detections = detect_vehicles(
                    model,
                    detector_frame,
                    settings["confidence"],
                    settings["image_size"],
                )
                sampled_counts.append(assign_detections_to_lanes(detections, rois))
                if annotated_frame is None:
                    annotated_frame = draw_lane_rois(annotated, rois)
                sampled_frames += 1
            frames_read += 1
            if frames_read % 25 == 0:
                progress.progress(
                    min(1.0, frames_read / max(1, settings["max_frames"]))
                )
    finally:
        capture.release()
        progress.empty()

    averages = average_vehicle_counts(sampled_counts, list(APPROACHES))
    plan = make_cycle_plan(
        averages,
        cycle_length=settings["cycle_length"],
        minimum_green=settings["minimum_green"],
        maximum_green=settings["maximum_green"],
        yellow_seconds=settings["yellow_seconds"],
        all_red_seconds=settings["all_red_seconds"],
        max_change_seconds=settings["max_change_seconds"],
        vehicle_weights=settings["vehicle_weights"],
    )
    return {
        "averages": averages,
        "plan": plan,
        "annotated_frame": annotated_frame,
        "frames_read": frames_read,
        "sampled_frames": sampled_frames,
        "measured_seconds": frames_read / fps if fps > 0 else 0.0,
    }


def _render_algorithm_details(result: dict, settings: dict) -> None:
    with st.expander("How the timing was calculated"):
        plan = result["plan"]
        rows = []
        for lane, detail in plan["details"].items():
            rows.append({
                "Lane": lane,
                "Average counts/frame": ", ".join(
                    f"{vehicle}: {detail['counts'].get(vehicle, 0.0):.2f}"
                    for vehicle in VEHICLE_WEIGHTS
                ),
                "Demand arithmetic": detail["arithmetic"],
                "Weighted demand": round(detail["demand"], 3),
                "Share": f"{detail['share']:.1%}",
                "Proposed green (s)": detail["proposed_green"],
                "Applied limit": detail["limit_note"],
                "Green (s)": detail["green_seconds"],
                "Red (s)": detail["red_seconds"],
            })
        st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
        st.write(
            f"Available green = target cycle ({plan['target_cycle_length_seconds']} s) "
            f"− four lanes × (yellow {settings['yellow_seconds']} s + "
            f"all-red {settings['all_red_seconds']} s) "
            f"= {plan['available_green_seconds']} s, before green bounds."
        )
        st.write(
            f"Actual cycle = sum of each lane's green + yellow + all-red "
            f"= {plan['cycle_length_seconds']} s. Red = cycle − green − yellow."
        )
        st.caption(
            "Weights are prototype values, not official PCU values. When demand is "
            "zero, every lane receives minimum green."
        )


def _render_signal_view(result: dict, settings: dict) -> None:
    plan = result["plan"]
    cycle = build_cycle(
        plan["greens"],
        yellow_seconds=settings["yellow_seconds"],
        all_red_seconds=settings["all_red_seconds"],
    )
    cycle_length = plan["cycle_length_seconds"]
    elapsed = st.slider(
        "Simulation time (seconds)",
        min_value=0,
        max_value=max(0, cycle_length - 1),
        value=0,
        key="traffic_simulation_time",
    )
    states = lane_signal_states(cycle, elapsed)
    colors = {"GREEN": "#16a34a", "YELLOW": "#eab308", "RED": "#dc2626"}
    columns = st.columns(len(APPROACHES))
    for column, lane in zip(columns, APPROACHES):
        state = states[lane]
        with column:
            st.markdown(
                f"<div style='text-align:center;border:1px solid #ccc;padding:12px;"
                f"border-radius:8px'><div>{lane}</div><div style='margin:8px auto;"
                f"width:28px;height:28px;border-radius:50%;"
                f"background:{colors[state['state']]}'></div>"
                f"<strong>{state['state']}</strong><br>"
                f"{state['seconds']}s</div>",
                unsafe_allow_html=True,
            )


def render_traffic_analysis() -> None:
    """Render the minimal upload, analysis, result, and scrub workflow."""
    st.title("Traffic Analysis")
    video_path, source_id = _uploaded_video()
    analyze = st.button("Analyze traffic", type="primary")
    if video_path is None:
        return
    try:
        first_frame, fps, _, duration = _get_frame(video_path)
    except ValueError as exc:
        st.error(str(exc))
        return

    settings = _render_advanced_settings()
    rois = _render_roi_setup(first_frame)
    preprocess = _render_dip(first_frame)
    signature = (
        source_id,
        json.dumps(rois, sort_keys=True) if rois else "",
        preprocess,
        json.dumps(settings, sort_keys=True),
    )
    if analyze:
        if rois is None:
            st.error("Correct the four lane polygons before analyzing.")
        elif not VEHICLE_MODEL_PATH.exists():
            st.error(f"YOLO model weight is missing: {VEHICLE_MODEL_PATH}")
        else:
            try:
                result = _analyze_video(
                    video_path, rois, preprocess, settings, fps
                )
                result["video_duration"] = duration
                st.session_state["traffic_analysis_result"] = result
                st.session_state["traffic_analysis_signature"] = signature
            except (ModelUnavailableError, ValueError, OSError) as exc:
                st.error(f"Traffic analysis failed: {exc}")

    result = st.session_state.get("traffic_analysis_result")
    if (
        result is None
        or st.session_state.get("traffic_analysis_signature") != signature
    ):
        return

    if result["annotated_frame"] is not None:
        st.image(
            cv2.cvtColor(result["annotated_frame"], cv2.COLOR_BGR2RGB),
            caption="Annotated frame: detected vehicles and four simulated-approach ROIs",
            use_container_width=True,
        )
    rows = []
    for lane in APPROACHES:
        detail = result["plan"]["details"][lane]
        counts = detail["counts"]
        rows.append({
            "Lane": lane,
            "Cars": round(counts.get("car", 0.0), 2),
            "Motorcycles": round(counts.get("motorcycle", 0.0), 2),
            "Buses": round(counts.get("bus", 0.0), 2),
            "Trucks": round(counts.get("truck", 0.0), 2),
            "Demand": round(detail["demand"], 2),
            "Green (s)": detail["green_seconds"],
            "Red (s)": detail["red_seconds"],
        })
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
    st.caption(f"Measured over {result['measured_seconds']:.1f} seconds of video.")
    st.caption("Recommended plan for the next cycle.")
    st.caption(
        "The general COCO model may under-detect small vehicles in overhead views."
    )
    _render_signal_view(result, settings)
    _render_algorithm_details(result, settings)
    st.caption(
        "Simulation and recommendation only. Not connected to real signals. "
        "Counts are sampled detections, not unique vehicles."
    )
