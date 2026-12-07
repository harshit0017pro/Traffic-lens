# Traffic Lens Study Guide

This guide explains the project in beginner-friendly language. It describes only functions and results that exist in the current implementation.

## 1. Project Structure

- `config.py`: stores folders and model paths.
- `dip/image_processing.py`: applies DIP operations to NumPy images.
- `detection/vehicle_detector.py`: loads YOLO, detects vehicles and processes images/videos.
- `detection/plate_recognizer.py`: preprocesses plate crops and calls EasyOCR.
- `traffic_control/density.py`: calculates weighted lane demand.
- `traffic_control/signal_optimizer.py`: calculates demand, shares, green/red times, and sequential signal phases.
- `traffic_control/cycle_controller.py`: averages sampled detections in each cycle and prepares only the following cycle's plan.
- `traffic_control/lane_rois.py`: validates and saves four lane polygons and assigns detections by their box bottom-centre.
- `dashboard/traffic_analysis.py`: connects video upload, collapsed settings, optional DIP preprocessing, YOLO, lane counts, and scrub-mode signals.
- `challan/fine_calculator.py`: loads configured fines and creates challan IDs.
- `database/db.py`: inserts and retrieves SQLite records.
- `challan/challan_generator.py`: creates PDF challans.
- `dashboard/app.py`: Streamlit pages.
- `tests/`: verifies modules independently.

## 2. DIP Module

### Grayscale

- **Does:** converts B, G, R channels into one brightness value.
- **Input:** BGR or grayscale image.
- **Output:** two-dimensional grayscale image.
- **Example:** pixel `(180, 100, 50)` becomes one calculated brightness value.
- **Viva:** grayscale simplifies algorithms because there is only one channel instead of three.

### Gaussian and Median Blur

- Gaussian blur averages neighbouring pixels using a Gaussian weight.
- Median blur replaces a pixel with the median neighbouring value.
- **Example:** removing isolated bright dots before thresholding.
- **Viva:** median blur is often better for impulse/salt-and-pepper noise.

### CLAHE

- **Does:** improves local contrast.
- **Input:** image plus clip limit.
- **Output:** contrast-enhanced grayscale image.
- **Example:** text in a dark plate becomes easier to distinguish.
- **Viva:** CLAHE improves small regions instead of changing the whole image once.

### Sobel and Canny

- Sobel calculates brightness gradient magnitude to show edges.
- Canny is a complete edge pipeline using gradient strength and threshold hysteresis.
- **Example:** a plate border produces strong edge lines.
- **Limitation:** shadows and low contrast can create extra edges.

### Otsu and Adaptive Threshold

- Otsu chooses one global threshold automatically.
- Adaptive threshold calculates thresholds for local regions.
- **Example:** Otsu works well for two clear brightness groups; adaptive threshold handles uneven lighting.
- **Use in OCR:** try adaptive threshold for a plate with shadows, then compare with Otsu.

### Morphology

- Erosion shrinks foreground regions.
- Dilation expands foreground regions.
- Opening removes small white noise; it is erosion followed by dilation.
- Closing joins small gaps; it is dilation followed by erosion.

### Contours, HSV, Perspective and Zoom

- Contours trace connected boundary paths.
- HSV separates colour using hue, saturation and value. It is useful for red/yellow/green traffic-light areas.
- Perspective transformation changes quadrilateral image coordinates into a rectangular view.
- Zoom enlarges and crops around the centre, preserving output dimensions.

### Optional Vehicle Preprocessing

`preprocess_vehicle_image()` returns the original color frame, a CLAHE-enhanced color frame, and a Gaussian-blurred frame. The dashboard can send either the original or the final processed frame to YOLO.

**Example:** if low contrast hides vehicle boundaries, compare the detector output using the original frame and the CLAHE-plus-blur frame. This is a comparison only; preprocessing is not guaranteed to improve detections.

The pipeline preview expander shows original → CLAHE and CLAHE → Gaussian blur pairs.

### Traffic-Signal HSV Sampling

`classify_signal_state()` takes a user-marked image crop, creates red/yellow/green HSV masks, counts the mask pixels and reports the largest color region.

**Example:** a crop with 400 red pixels and 5 green pixels reports RED.

This is a color heuristic, not a certified signal detector, and it does not control or validate the simulated signal plan.

### Perspective Transform

`perspective_transform()` accepts four source points and transforms that quadrilateral to a rectangular top view.

**Example:** the four corners of a lane patch can be transformed to reduce visible perspective skew. The current dashboard displays the warp but does not feed that image to the vehicle detector.

## 3. Vehicle Detection

The main file is `detection/vehicle_detector.py`.

### `count_vehicle_classes(results, allowed_names=None)`

- **Input:** YOLO result objects.
- **Output:** dictionary containing four vehicle counts.
- **How it works:** read a detected class ID, convert it to the class name, and increase that name's count if allowed.
- **Example:** two cars, one truck and one person become `car=2, truck=1, person ignored`.

### `load_yolo_model(model_path)`

- **Input:** path to a `.pt` file.
- **Output:** loaded YOLO model or `ModelUnavailableError`.
- **How it works:** import Ultralytics, verify the file exists, then construct `YOLO(path)`.
- **What `yolov8n.pt` is:** pretrained nano YOLOv8 weights for general COCO object detection.
- **Limitation:** it is not a trained Indian number-plate or violation detector.

### `detect_vehicles(model, image, confidence)`

- **Input:** model, NumPy image and confidence threshold.
- **Output:** annotated image, count dictionary and detection details.
- **Confidence example:** `0.87` means the model reports 87% confidence for that detection, but confidence is not a guarantee.
- **Bounding box example:** `[120, 80, 220, 180]` means left, top, right and bottom.

### `process_video(model, video_path, confidence, frame_limit)`

- **Input:** model, video path and limits.
- **Output:** annotated frames, accumulated sampled counts and processed-frame count.
- It processes every tenth frame up to 120 frames.
- **Limitation:** the same car in 20 frames will contribute 20 detections. It is not unique counting.

## 4. Traffic Demand

`traffic_control.signal_optimizer.calculate_lane_demand()` uses:

- Cars: 1.0
- Motorcycles: 1.5
- Buses: 2.0
- Trucks: 2.0

**Example:** 2 cars and 1 truck produce `2 × 1.0 + 1 × 2.0 = 4.0` demand.

These are prototype weights, not legal passenger-car-unit standards.

`make_cycle_plan()` computes shares, multiplies each share by available green time, applies the configured bounds and optional change limit, and reports the calculation used for each lane.

`build_cycle()` creates sequential phases: GREEN, YELLOW and ALL_RED. The current code does not allow two approaches to show green at the same time.

### Video Measurement and Recommended Plan

The current dashboard treats the uploaded video as one measurement window. It averages each vehicle class's detections per sampled frame for each lane, then presents one recommendation for the next cycle. It does not claim that a short clip is itself a complete cycle.

**Example:** if North averages 4 cars and East averages 2 cars, prototype demand is North `4 × 1.0 = 4`, East `2 × 1.0 = 2`; their shares are two-thirds and one-third before configured green bounds and any change limit.

Available green equals target cycle length minus one yellow and all-red clearance per sequential lane. The actual plan's cycle length is the sum of each lane's green, yellow, and all-red time. Red equals cycle length minus that lane's green and yellow; all-red is therefore part of red. Scrubbing the simulation changes the displayed phase and countdown, not the plan.

The configured weights (car 1.0, motorcycle 1.5, bus 2.0, truck 2.0) are clearly marked **prototype values**, not official PCU factors. The weighted arithmetic is centralized in `calculate_lane_demand()` in `traffic_control/density.py`.

### Polygon Lane ROIs

The dashboard displays a JSON editor for four polygon regions. Saving validates points and writes `lane_rois.json`. A detection is assigned to the first ROI that contains its bounding-box center.

The generated starting polygons are only geometry placeholders. They must be adjusted for the real camera. For a single camera, North/South/East/West are labels for four simulated approaches—not verified physical directions.

### Video Measurements

The pipeline samples every selected Nth frame and counts detections inside each polygon. These are detections per sampled frame, not unique vehicle counts. Unique counts require a tracker such as ByteTrack.

## 5. Plate Recognition

`preprocess_plate()` performs resize, CLAHE, bilateral filtering, Otsu thresholding and closing.

`normalize_indian_plate()` removes spaces and punctuation and converts text to uppercase.

**Example:** `mh-12 ab 1234` becomes `MH12AB1234`.

`validate_indian_plate()` checks only a common format pattern. It does not verify a real registration database.

`recognize_plate_text()` calls EasyOCR and can return text plus OCR confidence. Language assets are not automatically downloaded in this project; they must already be available locally. OCR may be inaccurate, so the dashboard provides manual correction.

## 6. Challans

`fine_calculator.py` loads `fine_rules.json`.

**Example:** `No helmet` returns 500 demonstration rupees, and `Red-light jumping` returns 1000.

`generate_challan_id()` makes an identifier such as `TL-A1B2C3D4E5F6`.

`database/db.py` stores the ID, vehicle registration, violation, date/time, fine, evidence path and manual verification flag.

`challan_generator.py` creates a labelled PDF. The PDF explicitly says that it is simulated and not a legal government challan.

## 7. Testing

The current project has 35 tests:

- 9 DIP tests
- 1 project-folder test
- 14 traffic-control and ROI tests
- 3 plate-recognition tests
- 6 challan tests
- 2 vehicle-detection tests

A test should check one behaviour and make that behaviour obvious. Fake detection objects are used so vehicle counting can be tested without downloading or using a model.

## 8. Likely Viva Questions

**What is the purpose of this project?**  
It demonstrates DIP, computer vision, weighted signal recommendations and simulated challan workflows for academic use.

**What is YOLO?**  
YOLO is a real-time object-detection model that predicts object categories and bounding boxes in one forward pass.

**Why are different vehicle categories weighted?**  
The prototype weights represent different traffic demand contributions. They are not official road-engineering standards.

**How is confidence interpreted?**  
It is the model's probability estimate for a detection. A higher threshold is stricter but can miss objects.

**How does Otsu thresholding work?**  
It searches for a global threshold that separates background and foreground using pixel intensity classes.

**Why is the number-plate weight separate?**  
The general COCO YOLO model is trained for general objects and does not reliably specialize in Indian number plates.

**Why does EasyOCR require manual verification?**  
OCR can confuse characters and cannot prove that a registration belongs to a real vehicle.

**How is a challan stored?**  
As a row in a SQLite table with a unique application-generated ID and all relevant form fields.

**What is NOT implemented?**  
Real helmet detection, seat-belt detection, stop-line logic, red-light jumping detection, plate model training, live traffic-light control and unique vehicle tracking.

**Can this control real traffic signals?**  
No. It is a recommendation and simulation project only.
