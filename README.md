# AI-Powered Smart Parking Guidance and Occupancy Prediction System

An AI and computer vision-based system that detects occupied/vacant parking spaces in real-time and predicts future availability using machine learning. Validated using PKLot-style labeled data.

## SDG Alignment
- **SDG 9** — Industry, Innovation and Infrastructure
- **SDG 11** — Sustainable Cities and Communities
- **SDG 13** — Climate Action

## Features
- Real-time vehicle detection using **YOLOv8-nano**
- Multi-zone parking lot simulation (Zone A, B, C) with visual overlays
- ML-based parking availability prediction (Random Forest)
- PKLot dataset integration and detection accuracy evaluation
- Search time comparison simulation (Baseline vs AI guidance)
- Interactive browser dashboard (Flask + Chart.js)
- Matplotlib performance charts for project report
- User booking, payments, admin panel, and license plate recognition

## Expected Results
| Metric | Target | How to verify |
|--------|--------|---------------|
| Detection accuracy | 90–95% | `python evaluate_detection.py` |
| Prediction accuracy | 85–90% | `python evaluate_prediction.py` |
| Search time reduction | 25–35% | `python search_time_simulation.py` |

## Tech Stack
- Python 3.10+
- YOLOv8 (Ultralytics), OpenCV, Flask
- NumPy, Pandas, Scikit-learn, Matplotlib
- PostgreSQL + Docker (optional)

## Project Structure
```
smart-parking-ai/
├── app.py                      # Main Flask application & dashboard
├── detect_parking.py           # Standalone CV detection
├── define_parking_spots.py     # Mark parking spots on video
├── define_zones.py             # Assign spots to zones A/B/C
├── generate_data.py            # Generate historical occupancy CSV
├── train_model.py              # Train Random Forest predictor
├── search_time_simulation.py   # Baseline vs AI search time
├── setup_pklot_sample.py       # Create PKLot-style labeled samples
├── download_pklot.py           # Download full PKLot dataset
├── evaluate_detection.py       # Detection accuracy evaluation
├── evaluate_prediction.py      # Prediction accuracy evaluation
├── generate_charts.py          # Matplotlib report charts
├── run_pipeline.py             # Run full pipeline end-to-end
├── pklot_utils.py              # PKLot XML parsing utilities
├── parking_history.csv         # Historical occupancy logs
├── search_time_results.json    # Search time metrics
├── evaluation_results.json     # Accuracy metrics (generated)
├── models/parking_predictor.pkl  # Trained ML model
├── static/charts/              # Generated PNG charts
├── templates/                  # Flask HTML templates
├── videos/parking.mp4          # Input video
├── Dockerfile & docker-compose.yml
└── requirements.txt
```

## Quick Start

### 1. Install dependencies
```bash
cd smart-parking-ai
python -m venv venv
venv\Scripts\activate        # Windows
pip install -r requirements.txt
```

### 2. Run full pipeline (recommended)
```bash
python run_pipeline.py
```
This runs: PKLot sample setup → data generation → model training → evaluation → simulation → chart generation.

### 3. Start the dashboard
```bash
python app.py
```
Open: http://127.0.0.1:5000

### Manual setup (step by step)
```bash
python define_parking_spots.py   # Mark spots (left-click add, right-click remove, 's' save)
python define_zones.py           # Create zones A, B, C
python setup_pklot_sample.py     # PKLot-style labeled frames
python generate_data.py          # Historical occupancy CSV
python train_model.py            # Train prediction model
python evaluate_detection.py     # Detection accuracy
python evaluate_prediction.py    # Prediction accuracy
python search_time_simulation.py # Search time comparison
python generate_charts.py        # Report charts → static/charts/
python app.py
```

### PKLot full dataset (optional)
```bash
python download_pklot.py
python evaluate_detection.py
```

### Docker
```bash
docker-compose up --build
```

## Dashboard Sections
- Live video feed with occupancy overlays
- Zone-based status and smart recommendations
- Detection & prediction accuracy metrics
- Search time comparison charts (Chart.js + Matplotlib)
- 24-hour occupancy pattern and 6-hour forecast

## License
MIT License — Educational Project
