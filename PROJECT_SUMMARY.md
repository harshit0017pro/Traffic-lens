# Traffic Lens - Current Project Summary

## Current State

The visible navigation contains Traffic Analysis, How the Algorithm Works, and Project Information. Home, plate-recognition, and challan routes are hidden; their implementations, database, and tests are retained.

## Implemented and Verified

- Python 3.11 `.venv`
- DIP processing module with 13 image algorithms/utilities
- Ultralytics vehicle detector and real-weight image test
- Lane-demand calculation using configured prototype weights
- Editable, persisted polygon ROIs for four simulated approaches
- Optional CLAHE and Gaussian preprocessing before YOLO
- Per-video sampled-frame count averages by lane and vehicle class
- Prototype weighted-demand calculation, lane shares, and bounded green-time recommendation for the next cycle
- Configurable minimum/maximum green, yellow, all-red, cycle target, and optional green-change limit
- Sequential green, yellow, and all-red phases; one approach green at a time
- Scrub-mode signal display
- Collapsed Advanced settings, Lane ROI setup, DIP preprocessing, and timing-calculation expanders
- Bottom-centre vehicle-box assignment to lane polygons
- Conflict validation requiring explicit compatible groups
- Plate preprocessing, normalization and basic Indian-format validation
- Optional EasyOCR integration for manually selected plate crops
- Fine rules loaded from `fine_rules.json`
- SQLite insertion and retrieval
- Unique simulated challan ID creation
- ReportLab PDF creation
- Streamlit pipeline integration with an annotated frame and one lane-results table
- 40 passing pytest tests
- Streamlit HTTP verification returned `200 OK`

## Files by Function

- `dip/image_processing.py`: DIP operations
- `detection/vehicle_detector.py`: YOLO loading, counting and image/video processing
- `detection/plate_recognizer.py`: plate preprocessing and OCR
- `traffic_control/density.py`: weighted lane demand
- `traffic_control/signal_optimizer.py`: green timing and signal cycle
- `traffic_control/cycle_controller.py`: cycle measurement averaging and next-cycle plans
- `traffic_control/lane_rois.py`: polygon ROI validation, storage, assignment and visualization
- `challan/fine_calculator.py`: fine rules and challan ID
- `challan/challan_generator.py`: PDF generation
- `database/db.py`: SQLite operations
- `dashboard/app.py`: Streamlit UI
- `tests/`: pytest coverage

## Model and Dataset Status

- `models/yolov8n.pt` is present and was downloaded from the official Ultralytics assets release. Size: 6,534,387 bytes.
- Real image detection was verified on `data/sample/ultralytics_bus_sample.jpg`; one bus was detected and saved to `outputs/processed_images/vehicle_detection_bus.jpg`.
- The provided sample video was previously processed in the dashboard for 53 sampled frames with default editable quadrant polygons. The current simplified dashboard implementation has not yet been re-verified against that clip.
- `lane_rois.json` is created when the user saves ROI coordinates in the dashboard.
- No number-plate model weight is present.
- No training datasets are integrated.

## Verification Results

- Latest pytest run: `40 passed`
- `pip check`: `No broken requirements found.`
- Integrated dashboard startup: HTTP `200 OK`

## Current Limitations

- Vehicle detections in videos are sampled-frame detections, not unique tracked vehicles.
- Previous sample-video verification used initial quadrant polygons; adjust and validate ROIs for each camera.
- Real footage did not cover a full configured cycle; only unit tests verify next-cycle planning and fixed-cycle behavior.
- Plate recognition requires a manually selected crop and EasyOCR may be inaccurate.
- EasyOCR language assets are not automatically downloaded; OCR requires assets already available locally.
- Number-plate YOLO, helmet, red-light and seat-belt automated detectors are not trained.
- Signal timing is not connected to real hardware.
- Fine values are configurable demonstration values.
- The sample-video run does not establish full-cycle timing behavior; the video is a measurement window and produces a next-cycle recommendation.

## Future Work

- Add ByteTrack or a comparable tracker
- Add a clickable ROI editor and validate ROI placement against annotated footage
- Test the next-cycle adaptation on longer, labelled traffic video
- Train/integrate Indian plate and violation detectors
- Add stop-line and red-light crossing logic
- Add datasets and training documentation
- Improve security, authentication and audit trails
