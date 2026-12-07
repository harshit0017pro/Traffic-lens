# Traffic Lens

Traffic Lens is an undergraduate academic project demonstrating DIP, YOLO vehicle detection, weighted traffic signal recommendations, manual number-plate OCR, and SQLite-backed simulated e-challans.

## Verified MVP Features

- DIP: grayscale, blur, median filter, CLAHE, Sobel, Canny, Otsu, adaptive threshold, morphology, contours, HSV, perspective and zoom utilities
- YOLO vehicle detection for cars, motorcycles, buses and trucks
- Real image test using the official Ultralytics `yolov8n.pt` weight
- Lane demand calculation and bounded green-time recommendation
- Sequential green, yellow and all-red cycle simulation
- Indian-registration text normalization and basic format validation
- EasyOCR integration for manually cropped plate regions
- SQLite challan storage
- Configurable demonstration fine rules
- ReportLab PDF challan generation
- Streamlit dashboard integration
- Four editable polygon ROIs persisted in `lane_rois.json`
- Simplified video-to-traffic-plan workflow with one annotated frame, one lane-results table, and scrub-mode signals
- Sampled-frame class averages from the uploaded video produce a recommendation for the next cycle
- Demand arithmetic and timing details are available in a collapsed expander

## Technology Stack

Python 3.11, OpenCV, NumPy, Ultralytics YOLO, PyTorch, EasyOCR, Streamlit, SQLite, ReportLab, Pandas, Matplotlib and pytest.

## Installation on Windows

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Run

```powershell
.\.venv\Scripts\python.exe -m streamlit run dashboard/app.py
```

Open `http://127.0.0.1:8501`.

## Tests

```powershell
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m pytest -v
```

## Verified Test Count

The latest run collected 40 tests and reported `40 passed`.

## Sample Vehicle Detection

The official vehicle weight is present:

```text
C:\College projects\Practical\models\yolov8n.pt
```

Its size is 6,534,387 bytes. The sample image `data/sample/ultralytics_bus_sample.jpg` yielded one bus detection with confidence `0.8734484910964966`, saved as `outputs/processed_images/vehicle_detection_bus.jpg`.

The user-provided `data/sample/3696011-hd_1920_1080_24fps.mp4` was processed in the dashboard: 53 frames were sampled over the 22-second video, and the pipeline produced one partial-cycle plan using the default editable quadrant ROIs. The video is shorter than the configured cycle, so an observation-driven following-cycle plan was not verified on real footage. The ROIs must be edited for the actual camera.

## Dashboard Navigation

- **Traffic Analysis**: upload a video, analyze vehicles, review lane counts and green/red recommendations, and scrub the signal view. Advanced settings, ROI editing, DIP preprocessing, and the calculation details are collapsed by default.
- **How the Algorithm Works**
- **Project Information**

Home, Number Plate Recognition, E-Challan Management, and Challan History are not in the navigation. Their existing implementations, database and tests are retained.

The Traffic Analysis page no longer presents the perspective-transform or HSV sampling tools. Their reusable image-processing functions remain in `dip/image_processing.py`.

The saved lane ROI file is `lane_rois.json`. The initial quadrant polygons are geometry placeholders and should be adjusted to fit the selected video before analysis.

## Limitations

- This MVP does not control real traffic lights.
- Green/yellow/all-red output is a recommendation and simulation.
- The initial plan is an equal-demand startup plan. A cycle's measurements only influence the next cycle.
- Per-cycle averages use sampled frames; they are not unique-vehicle counts or time-weighted traffic flow.
- Real sample-video verification covered only four sampled frames, not a full cycle.
- YOLO vehicle weight does not count unique vehicles without tracking. Video processing counts sampled detections.
- The general COCO YOLO weight does not reliably detect Indian number plates.
- No separate plate detector weight has been trained or provided.
- EasyOCR accuracy is not guaranteed and requires manual verification.
- No helmet, seat-belt and red-light detection is not trained in this MVP. These violators are manually selected.
- No stop-line crossing or real signal-state integration is implemented.
- Fine amounts are demonstration values only.
- Challans are simulated academic records, not legal government documents.

## Future Work

- Add ByteTrack for unique vehicle counting
- Train or integrate an Indian number-plate detector
- Train no-helmet and helmet models
- Add calibrated stop-line and signal-state logic
- Add real traffic datasets with documented train/validation/test splits
- Add authentication and auditable challan workflows
- Improve OCR correction and validation
- Add tracking, a clickable ROI editor, longer video tests and a more complete cycle-control validation against real annotated traffic data

## Academic Disclaimer

Traffic Lens is not connected to a government system and must not be used to issue real fines or control public intersections.
