"""Traffic Lens Streamlit dashboard."""

import tempfile
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st

from challan.challan_generator import generate_challan_pdf
from challan.fine_calculator import calculate_fine, generate_challan_id
from config import (
    DATABASE_PATH,
    OUTPUTS_DIR,
    PLATE_MODEL_PATH,
    VEHICLE_CONFIDENCE,
    VEHICLE_MODEL_PATH,
)
from database.db import get_challans, insert_challan
from detection.vehicle_detector import (
    ModelUnavailableError,
    detect_vehicles,
    load_yolo_model,
    process_video,
)
from detection.plate_recognizer import OCRUnavailableError, recognize_plate_text
from dashboard.traffic_analysis import render_traffic_analysis
from dip.image_processing import (
    adaptive_threshold,
    canny_edges,
    clahe_enhancement,
    gaussian_blur,
    grayscale,
    median_filter,
    morphology,
    otsu_threshold,
    preprocess_plate_steps,
    sobel_edges,
    zoom_image,
)
from traffic_control.density import calculate_lane_demands
from traffic_control.signal_optimizer import build_cycle, calculate_green_times


st.set_page_config(page_title="Traffic Lens", page_icon="🚦", layout="wide")
st.sidebar.title("Traffic Lens")
page = st.sidebar.radio(
    "Navigate",
    ["Traffic Analysis", "How the Algorithm Works", "Project Information"],
)

if page == "Home":
    st.title("Traffic Lens")
    st.subheader("Traffic monitoring, signal recommendations, and academic challan simulation")
    st.warning("Academic demonstration only. This application does not control real traffic lights or issue legal government challans.")
    challans = get_challans(DATABASE_PATH)
    col1, col2, col3 = st.columns(3)
    col1.metric("Model weight", "Available" if VEHICLE_MODEL_PATH.exists() else "Missing")
    col2.metric("Simulated challans", len(challans))
    col3.metric("Plate detector weight", "Available" if PLATE_MODEL_PATH.exists() else "Missing")
    st.caption("No demo detections are generated. Vehicle detections require an uploaded or selected video and the local YOLO weight.")

elif page == "Traffic Analysis":
    render_traffic_analysis()

elif page == "How the Algorithm Works":
    st.title("How the Algorithm Works")
    st.markdown(
        """
        1. **Sample the video.** YOLO analyzes every configured Nth frame.
           A detection belongs to a lane when the bottom-centre of its box is
           inside that lane's polygon.
        2. **Average detections.** For each lane and vehicle class, sampled
           detection counts are averaged. These are not unique-vehicle counts.
        3. **Calculate weighted demand.** Demand is
           `car weight × cars + motorcycle weight × motorcycles + bus weight × buses
           + truck weight × trucks`. The displayed weights are prototype values,
           not researched PCU values.
        4. **Calculate shares.** Each lane's demand is divided by total demand.
           If demand is zero, every lane receives minimum green.
        5. **Allocate green.** Available green is the target cycle less one
           yellow and all-red interval for every sequential lane. Each share is
           multiplied by available green, then min/max limits and an optional
           previous-plan change limit are applied.
        6. **Calculate the plan.** Lanes are served one at a time by default.
           Cycle length is the sum of green, yellow, and all-red time for every
           lane. Red time is cycle length minus that lane's green and yellow;
           all-red is therefore included in red.

        A video is one measurement window, not a complete signal cycle. Its
        measurements produce a recommendation for the **next cycle**. The
        simulation is not connected to real traffic signals.
        """
    )

elif page == "DIP Image Processing Lab":
    st.title("DIP Image Processing Lab")
    st.write("Compare common DIP algorithms on an uploaded image. These demonstrations process pixels; they do not detect violations.")

    uploaded_file = st.file_uploader("Upload a JPG or PNG image", type=["jpg", "jpeg", "png"])
    algorithm = st.selectbox(
        "Choose an algorithm",
        ["Grayscale", "Gaussian Blur", "Median Filter", "CLAHE", "Sobel", "Canny", "Otsu", "Adaptive Threshold", "Morphology", "Zoom"],
    )

    if uploaded_file:
        file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
        original = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

        if original is None:
            st.error("The uploaded file could not be decoded as an image.")
        else:
            processed = original.copy()

            if algorithm == "Grayscale":
                processed = grayscale(original)
                explanation = "Converts red, green and blue values into one brightness value per pixel."
            elif algorithm == "Gaussian Blur":
                kernel = st.slider("Kernel size", 1, 21, 5, 2)
                processed = gaussian_blur(original, kernel)
                explanation = "Smooths noise using a weighted average of nearby pixels. Larger kernels blur more."
            elif algorithm == "Median Filter":
                kernel = st.slider("Kernel size", 1, 21, 5, 2)
                processed = median_filter(original, kernel)
                explanation = "Replaces each pixel with the median of nearby pixels. It is useful for salt-and-pepper noise."
            elif algorithm == "CLAHE":
                clip = st.slider("Clip limit", 0.5, 5.0, 2.0, 0.5)
                processed = clahe_enhancement(original, clip)
                explanation = "Enhances local contrast in small image regions, useful for unevenly lit number plates."
            elif algorithm == "Sobel":
                processed = sobel_edges(original)
                explanation = "Measures brightness changes horizontally and vertically to show edges."
            elif algorithm == "Canny":
                low = st.slider("Low threshold", 0, 255, 100)
                high = st.slider("High threshold", 0, 255, 200)
                processed = canny_edges(original, low, high)
                explanation = "Finds clean, connected edges using gradient strength and threshold hysteresis."
            elif algorithm == "Otsu":
                processed = otsu_threshold(original)
                explanation = "Automatically selects a brightness threshold that separates foreground and background."
            elif algorithm == "Adaptive Threshold":
                block = st.slider("Block size", 3, 51, 11, 2)
                constant = st.slider("Constant", 0, 20, 2)
                processed = adaptive_threshold(original, block, constant)
                explanation = "Calculates a threshold for each local region. It handles uneven image lighting better than one global threshold."
            elif algorithm == "Morphology":
                operation = st.selectbox("Operation", ["erosion", "dilation", "opening", "closing"])
                kernel = st.slider("Kernel size", 1, 15, 3, 2)
                processed = morphology(original, operation, kernel)
                explanation = "Uses a small neighbourhood to shrink or expand bright regions."
            else:
                scale = st.slider("Zoom scale", 1.0, 3.0, 1.5, 0.1)
                processed = zoom_image(original, scale)
                explanation = "Zooms around the image centre while preserving the original output dimensions."

            left, right = st.columns(2)
            with left:
                st.subheader("Original")
                st.image(cv2.cvtColor(original, cv2.COLOR_BGR2RGB), use_container_width=True)
            with right:
                st.subheader("Processed")
                if len(processed.shape) == 2:
                    st.image(processed, clamp=True, use_container_width=True)
                else:
                    st.image(cv2.cvtColor(processed, cv2.COLOR_BGR2RGB), use_container_width=True)

            st.info(explanation)
    else:
        st.warning("Upload an image to begin.")

elif page == "Vehicle Detection":
    st.title("Vehicle Detection")
    st.write("Uses a COCO-pretrained YOLO model to detect cars, motorcycles, buses and trucks.")

    if not VEHICLE_MODEL_PATH.exists():
        st.warning(
            f"No local YOLO weight was found at `{VEHICLE_MODEL_PATH}`. "
            "Place a downloaded pretrained weight there before running detection. "
            "A missing weight is not treated as a successful detection."
        )

    uploaded_file = st.file_uploader(
        "Upload an image or short video",
        type=["jpg", "jpeg", "png", "mp4", "avi", "mov"],
    )
    confidence = st.slider("Detection confidence", 0.10, 0.90, VEHICLE_CONFIDENCE, 0.05)

    if uploaded_file:
        suffix = Path(uploaded_file.name).suffix.lower()
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as temporary:
            temporary.write(uploaded_file.getbuffer())
            temporary_path = Path(temporary.name)

        try:
            model = load_yolo_model(VEHICLE_MODEL_PATH)

            if suffix in {".jpg", ".jpeg", ".png"}:
                image_bytes = np.asarray(bytearray(uploaded_file.getvalue()), dtype=np.uint8)
                image = cv2.imdecode(image_bytes, cv2.IMREAD_COLOR)
                if image is None:
                    st.error("The uploaded image could not be decoded.")
                else:
                    annotated, counts, detections = detect_vehicles(model, image, confidence)
                    left, right = st.columns(2)
                    with left:
                        st.subheader("Detection result")
                        st.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), use_container_width=True)
                    with right:
                        st.subheader("Vehicle count")
                        count_data = pd.DataFrame(
                            {"Vehicle type": list(counts), "Count": list(counts.values())}
                        )
                        st.dataframe(count_data, hide_index=True, use_container_width=True)
                        st.bar_chart(count_data.set_index("Vehicle type"))
                    if detections:
                        st.dataframe(pd.DataFrame(detections), use_container_width=True)
            else:
                frames, totals, processed_frames = process_video(
                    model, temporary_path, confidence=confidence, frame_limit=120
                )
                st.subheader("Processed video frames")
                st.caption(f"Processed {processed_frames} frames in groups of 10; up to 12 results are shown.")
                if frames:
                    for index in range(0, len(frames), 3):
                        columns = st.columns(3)
                        for column, frame in zip(columns, frames[index:index + 3]):
                            with column:
                                st.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), use_container_width=True)
                else:
                    st.warning("No readable sampled frames were found.")
                st.subheader("Vehicle detections by sampled frames")
                st.dataframe(
                    pd.DataFrame({"Vehicle type": list(totals), "Count": list(totals.values())}),
                    hide_index=True,
                    use_container_width=True,
                )
        except (ModelUnavailableError, ValueError) as exc:
            st.error(str(exc))
        finally:
            temporary_path.unlink(missing_ok=True)

elif page == "Traffic Video Monitoring":
    st.title("Traffic Video Monitoring")
    st.warning("Use an uploaded file. No model-generated or demo vehicle counts are shown automatically.")
    uploaded_video = st.file_uploader("Upload a traffic video", type=["mp4", "avi", "mov"])
    if uploaded_video:
        if not VEHICLE_MODEL_PATH.exists():
            st.error("The YOLO vehicle weight is missing. Uploading a video alone does not create detections.")
        else:
            with tempfile.NamedTemporaryFile(delete=False, suffix=Path(uploaded_video.name).suffix) as temp:
                temp.write(uploaded_video.getbuffer())
                video_path = temp.name
            try:
                model = load_yolo_model(VEHICLE_MODEL_PATH)
                frames, totals, processed = process_video(model, video_path, 0.25, 120)
                st.metric("Frames sampled", processed)
                st.dataframe(pd.DataFrame({"Vehicle type": list(totals), "Count": list(totals.values())}), hide_index=True)
                for frame in frames:
                    st.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), use_container_width=True)
            except (ModelUnavailableError, ValueError) as exc:
                st.error(str(exc))
            finally:
                Path(video_path).unlink(missing_ok=True)

elif page == "Smart Traffic Signal Management":
    st.title("Smart Traffic Signal Management")
    st.caption("Recommendation tool only. Opposing movement compatibility must be configured explicitly.")

    lanes = {}
    for lane_name in ("North", "South", "East", "West"):
        with st.expander(f"{lane_name} approach"):
            cars = st.slider(f"{lane_name} cars", 0, 100, 5, key=f"{lane_name}_cars")
            motorcycles = st.slider(f"{lane_name} motorcycles", 0, 100, 2, key=f"{lane_name}_motorcycles")
            buses = st.slider(f"{lane_name} buses", 0, 30, 1, key=f"{lane_name}_buses")
            trucks = st.slider(f"{lane_name} trucks", 0, 30, 1, key=f"{lane_name}_trucks")
            lanes[lane_name] = {"car": cars, "motorcycle": motorcycles, "bus": buses, "truck": trucks}

    demands = calculate_lane_demands(lanes)
    minimum_green = st.slider("Minimum green (seconds)", 10, 30, 15)
    maximum_green = st.slider("Maximum green (seconds)", 30, 120, 90)
    yellow = st.slider("Yellow (seconds)", 2, 10, 3)
    all_red = st.slider("All-red (seconds)", 1, 10, 2)

    green_times = calculate_green_times(demands, minimum_green, maximum_green)
    cycle = build_cycle(demands, minimum_green, maximum_green, yellow, all_red)

    st.subheader("Weighted demand")
    st.dataframe(pd.DataFrame({
        "Approach": list(demands),
        "Demand": list(demands.values()),
        "Recommended green": [green_times[name] for name in demands],
    }), hide_index=True)

    st.subheader("Sequential signal simulation")
    st.dataframe(pd.DataFrame(cycle), hide_index=True)

elif page == "Number Plate Recognition":
    st.title("Number Plate Recognition")
    st.warning("The general COCO YOLO model does not detect Indian number plates. No plate weight is assumed to exist.")
    if not PLATE_MODEL_PATH.exists():
        st.info("Plate YOLO weight status: not found. Manual plate cropping and EasyOCR are available without that weight.")

    uploaded_image = st.file_uploader("Upload a traffic image", type=["jpg", "jpeg", "png"])
    if uploaded_image:
        image_bytes = np.asarray(bytearray(uploaded_image.getvalue()), dtype=np.uint8)
        image = cv2.imdecode(image_bytes, cv2.IMREAD_COLOR)
        if image is None:
            st.error("Could not decode the image.")
        else:
            height, width = image.shape[:2]
            x = st.slider("Crop left", 0, width - 1, 0)
            y = st.slider("Crop top", 0, height - 1, 0)
            crop_width = st.slider("Crop width", 1, width - x, min(width, max(1, width // 3)))
            crop_height = st.slider("Crop height", 1, height - y, min(height, max(1, height // 8)))
            crop = image[y:y + crop_height, x:x + crop_width]

            left, right = st.columns(2)
            with left:
                st.image(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), caption="Original", use_container_width=True)
            with right:
                st.image(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB), caption="Manual crop", use_container_width=True)

            with st.expander("Plate-crop DIP pipeline: before and after each step"):
                plate_steps = preprocess_plate_steps(crop)
                step_names = list(plate_steps)
                for before_name, after_name in zip(step_names, step_names[1:]):
                    left_step, right_step = st.columns(2)
                    before_image = plate_steps[before_name]
                    after_image = plate_steps[after_name]
                    with left_step:
                        if len(before_image.shape) == 2:
                            st.image(before_image, caption=f"Before: {before_name}", clamp=True)
                        else:
                            st.image(
                                cv2.cvtColor(before_image, cv2.COLOR_BGR2RGB),
                                caption=f"Before: {before_name}",
                            )
                    with right_step:
                        if len(after_image.shape) == 2:
                            st.image(after_image, caption=f"After: {after_name}", clamp=True)
                        else:
                            st.image(
                                cv2.cvtColor(after_image, cv2.COLOR_BGR2RGB),
                                caption=f"After: {after_name}",
                            )

            if st.button("Run EasyOCR on manual crop"):
                try:
                    results = recognize_plate_text(crop)
                    if results:
                        st.dataframe(pd.DataFrame(results), hide_index=True)
                    else:
                        st.warning("EasyOCR returned no text. Manual correction is still available.")
                except (OCRUnavailableError, ValueError) as exc:
                    st.error(str(exc))

            manual_text = st.text_input("Manual correction / verification")
            if manual_text:
                normalized = manual_text.replace(" ", "").replace("-", "").upper()
                st.write("Normalized registration:", normalized)

elif page == "E-Challan Management":
    st.title("E-Challan Management")
    st.warning("This creates simulated academic records only.")

    registration = st.text_input("Registration number")
    violation = st.selectbox("Violation type", ["No helmet", "Red-light jumping", "Overspeeding", "No seat belt", "Number plate recognition"])
    evidence = st.file_uploader("Evidence image", type=["jpg", "jpeg", "png"])
    verified = st.checkbox("I manually verified this suspected violation")

    fine = calculate_fine(violation)
    st.metric("Configured demonstration fine", f"INR {fine}")

    if st.button("Create simulated challan"):
        evidence_path = ""
        if evidence:
            evidence_dir = OUTPUTS_DIR / "evidence"
            evidence_dir.mkdir(parents=True, exist_ok=True)
            evidence_path = evidence_dir / evidence.name
            evidence_path.write_bytes(evidence.getbuffer())

        challan_id = generate_challan_id()
        record = {
            "challan_id": challan_id,
            "registration_number": registration.strip().upper() or "UNVERIFIED",
            "violation_type": violation,
            "date_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "fine_amount": fine,
            "evidence_image_path": str(evidence_path),
            "manual_verified": verified,
        }
        insert_challan(DATABASE_PATH, record)
        pdf_path = OUTPUTS_DIR / "challans" / f"{challan_id}.pdf"
        generate_challan_pdf(record, pdf_path)
        st.success(f"Created {challan_id}")
        with open(pdf_path, "rb") as pdf_file:
            st.download_button("Download simulated PDF", pdf_file, file_name=pdf_path.name, mime="application/pdf")

elif page == "Challan History":
    st.title("Challan History")
    rows = get_challans(DATABASE_PATH)
    if rows:
        st.dataframe(pd.DataFrame(rows), use_container_width=True)
    else:
        st.info("No simulated challans have been created yet.")

elif page == "Project Information":
    st.title("Project Information")
    st.markdown("**Traffic Lens** is an academic MVP for DIP, YOLO vehicle detection, weighted signal recommendations, plate OCR, and simulated challan records.")
    st.info("No helmet and red-light jumping are manual/placeholder violations until suitable trained detectors and signal stop-line logic are implemented.")
