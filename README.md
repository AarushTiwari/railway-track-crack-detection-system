# Railway Track Crack Detection and Risk Assessment

A low-cost Python prototype that detects cracks in railway track images using a **pretrained YOLO-family model** (hosted on Roboflow) and converts the detections into a **0-100 risk score** and a **maintenance recommendation** using a **Random Forest** model.

> **Important:** The risk model is trained on **synthetic data** and the context inputs (days since maintenance, vibration, temperature) are **simulated**. The scores are for demonstration only and are **not** a validated measure of real railway safety.

---

## Problem

- Manual and specialised track inspection is slow, costly and subjective.
- A list of cracks does not tell maintainers what to repair first.
- Training a new detection model needs large datasets and heavy computing.

## Solution

This project reuses an existing pretrained detector (no training of a new detector) and adds a risk-scoring layer on top. The output is easy for a non-specialist to read: an annotated image and a CSV report with a risk level and a recommended action for every image.

## Features

- Detects cracks in track images (JPG/PNG) using a pretrained Roboflow model
- Filters detections with a confidence threshold of 0.3
- Extracts features: crack count, largest crack area (%), average confidence
- Combines them with maintenance context: days since maintenance, vibration, temperature
- Predicts a risk score (0-100) with `RandomForestRegressor`
- Classifies each image as **LOW / MEDIUM / HIGH** with a suggested action
- Saves annotated images (boxes drawn) and a CSV report with one row per image
- Runs on a normal laptop, no GPU needed

## How It Works

```
Track image --> Crack detection (Roboflow YOLO model) --> Feature extraction
                                                              |
Maintenance log (simulated) ---------------------------> Random Forest risk model
                                                              |
                                             Risk score 0-100 --> LOW / MEDIUM / HIGH
                                                              |
                                           Annotated image + report.csv
```

### Risk Levels

| Risk score | Level | Suggested response |
|---|---|---|
| 0 to below 30 | LOW | Continue routine monitoring and scheduled inspection |
| 30 to below 60 | MEDIUM | Arrange a more detailed inspection and assess maintenance needs |
| 60 to 100 | HIGH | Prioritise urgent inspection by qualified railway personnel |

*Thresholds are prototype-defined, not railway engineering standards.*

## Tech Stack

| Purpose | Tool |
|---|---|
| Language | Python 3.11 |
| Crack detection | Roboflow pretrained model (YOLO family) via `inference-sdk` |
| Image processing | Pillow |
| Numerical computing | NumPy |
| Reports and data | pandas |
| Risk model | scikit-learn (`RandomForestRegressor`) |
| Model saving | Joblib |
| Dataset | Railway Crack Detection, Roboflow Universe (CC BY 4.0) |
| Editor | Visual Studio Code |

## Project Structure

```
Railway_Crack_Project/
|-- code/
|   |-- detect_cracks.py        # calls the Roboflow crack detection model
|   |-- train_risk_model.py     # trains the Random Forest risk model
|   |-- final_system.py         # main script: runs the full pipeline
|-- maintenance/
|   |-- maintenance_log.csv     # simulated context data per image
|   |-- synthetic_sample.csv    # synthetic data for the risk model
|-- models/                     # saved Random Forest model
|-- test_images/                # input track images
|-- results/                    # annotated images and report.csv
|-- requirements.txt
|-- README.md
```

## Installation

1. **Clone the repository**
   ```bash
   git clone https://github.com/AarushTiwari/railway-track-crack-detection-system.git
   cd railway-track-crack-detection-system
   ```

2. **Create and activate a virtual environment**
   ```bash
   python -m venv venv
   venv\Scripts\activate          # Windows
   # source venv/bin/activate     # Mac / Linux
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Set your Roboflow API key**

   Get a free key from [Roboflow](https://roboflow.com). The key is read from an environment variable, so it is never stored in the code.

   Windows (PowerShell):
   ```powershell
   $env:ROBOFLOW_API_KEY="your_key_here"
   ```
   Mac / Linux:
   ```bash
   export ROBOFLOW_API_KEY="your_key_here"
   ```

## Usage

1. Put your track images in the `test_images/` folder.
2. Add one row per image in `maintenance/maintenance_log.csv`:
   ```csv
   image,days_since_maintenance,vibration,temperature
   Image - 669.jpg,200,6.5,42
   ```
   Images without a record use default values.
3. *(Optional)* Retrain the risk model on the synthetic data:
   ```bash
   python code/train_risk_model.py
   ```
4. Run the full pipeline:
   ```bash
   python code/final_system.py
   ```
5. Check the `results/` folder for the annotated images and `report.csv`.

## Sample Output

```
Image - 669.jpg    cracks=1  risk= 93.3  HIGH
Image - 672.jpg    cracks=2  risk= 52.3  MEDIUM
Image - 678.jpg    cracks=1  risk= 43.9  MEDIUM
Image - 679.jpg    cracks=2  risk= 28.3  LOW
Image - 680.jpg    cracks=0  risk= 24.9  LOW
Image - 681.jpg    cracks=1  risk= 50.7  MEDIUM
Image - 682.jpg    cracks=1  risk= 29.0  LOW
Image - 683.jpg    cracks=1  risk= 45.2  MEDIUM
```

On 8 test images: **1 HIGH (12.5%), 4 MEDIUM (50%), 3 LOW (37.5%)**.

### Screenshots

<!-- After adding your images to a "screenshots" folder, remove the comment marks below -->
<!-- ![Architecture](screenshots/architecture.png) -->
<!-- ![Annotated output](screenshots/annotated_output.png) -->
<!-- ![Terminal results](screenshots/terminal_results.png) -->

## Limitations

- Only 8 images were tested, so general performance is not established.
- The Random Forest is trained on synthetic data, so scores are illustrative only.
- Vibration, temperature and maintenance values are simulated, not real sensor data.
- No accuracy metrics (MAE, R², precision, recall) are reported yet.
- Zero detections does not mean a track is defect-free.

## Future Scope

- Real IoT sensors (ESP32 / Raspberry Pi with MQTT) for vibration and temperature
- Real-time image capture and edge computing
- GPS-based defect localisation
- Web dashboard with automated alerts
- Retraining the risk model on real inspection data
- Fine-tuning the detector on local track images
- Crack segmentation and geometric measurement
- Historical monitoring for predictive maintenance

## References

- Roboflow Universe: Railway Crack Detection Dataset (mayugam/railway-crack-detection-ibc2e), CC BY 4.0
- Pedregosa et al., *Scikit-learn: Machine Learning in Python*, JMLR 12, 2011
- Breiman, L., *Random Forests*, Machine Learning 45(1), 2001

## Author

**Aarush Tiwari**
B.Tech CSE, 6th Semester
[LinkedIn](https://linkedin.com/in/aarush-tiwari-54452133b) | aarush30122005@gmail.com
