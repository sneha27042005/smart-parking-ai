# 🚗 AI-Powered Smart Parking Guidance & Management System

> A complete end-to-end AI solution combining **Computer Vision**, **Machine Learning**, **License Plate Recognition**, and **Full-Stack Web Development** to revolutionize urban parking management.

![Status](https://img.shields.io/badge/status-production--ready-success)
![Python](https://img.shields.io/badge/Python-3.12-blue)
![Flask](https://img.shields.io/badge/Flask-3.0-green)
![Docker](https://img.shields.io/badge/Docker-Containerized-2496ED)
![PostgreSQL](https://img.shields.io/badge/PostgreSQL-15-336791)
![License](https://img.shields.io/badge/license-MIT-yellow)

---

## 🎯 SDG Alignment

| SDG | Goal | Contribution |
|-----|------|--------------|
| **SDG 9** | Industry, Innovation & Infrastructure | AI-driven smart infrastructure |
| **SDG 11** | Sustainable Cities & Communities | Reduces urban traffic congestion |
| **SDG 13** | Climate Action | Lowers CO₂ emissions from vehicle search |

---

## 📊 Key Performance Metrics

| Metric | Result |
|--------|--------|
| 🎯 **Detection Accuracy** | **100%** (on validation set) |
| 🤖 **Prediction R² Score** | **0.90** |
| 📉 **Search Time Reduction** | **14% – 85%** (depending on occupancy) |
| ⚡ **API Response Time** | < 100ms |
| 🏆 **Class Accuracy** | 88.89% |

---

## 🌟 Complete Module Architecture

```
AI SMART PARKING SYSTEM
│
├── 📷 Module 1: Parking Detection
│       ├── YOLOv8 Vehicle Detection
│       ├── Multi-Zone Occupancy Tracking
│       └── Real-time Status Updates
│
├── 👤 Module 2: User Application
│       ├── Registration & Authentication
│       ├── Slot Booking System
│       ├── Digital Wallet (Mock Payment)
│       └── Google Maps Navigation
│
├── 🔢 Module 3: License Plate Recognition
│       ├── EasyOCR Plate Detection
│       ├── Auto Entry/Exit Logging
│       └── Confidence Scoring
│
├── 📊 Module 4: Admin Dashboard
│       ├── Real-time Monitoring
│       ├── Revenue Analytics
│       ├── User Management
│       └── Vehicle Logs
│
└── ☁️ Module 5: Backend & Cloud
        ├── REST API (10+ Endpoints)
        ├── PostgreSQL Database
        ├── Docker Containerization
        └── API Documentation
```

---

## 🛠️ Tech Stack

### **AI / Machine Learning**
- **YOLOv8** (Ultralytics) — Real-time object detection
- **Scikit-Learn** — Random Forest prediction model
- **EasyOCR** — License plate recognition
- **OpenCV** — Computer vision processing

### **Backend**
- **Python 3.12**
- **Flask 3.0** — Web framework
- **Flask-Login** — Authentication
- **Flask-SQLAlchemy** — ORM
- **Gunicorn** — Production WSGI server

### **Database**
- **PostgreSQL 15** — Production database

### **Frontend**
- **HTML5 / CSS3 / JavaScript**
- **Chart.js** — Interactive data visualization
- **Responsive Design** — Mobile-friendly UI

### **DevOps**
- **Docker & Docker Compose** — Containerization
- **Git / GitHub** — Version control

---

## 📁 Project Structure

```
smart-parking-ai/
│
├── 🚀 Core Application
│   ├── app.py                          # Main Flask application
│   ├── config.py                       # Configuration & DB settings
│   ├── models.py                       # Database models
│   └── run_pipeline.py                 # Complete setup pipeline
│
├── 🤖 AI/ML Modules
│   ├── lpr_service.py                  # License Plate Recognition
│   ├── train_model.py                  # ML model training
│   ├── detect_parking.py               # Standalone detection
│   └── define_parking_spots.py         # Spot marking tool
│
├── 📊 Data & Evaluation
│   ├── generate_data.py                # Synthetic data generator
│   ├── evaluate_detection.py           # Detection accuracy tests
│   ├── evaluate_prediction.py          # ML model evaluation
│   ├── search_time_simulation.py       # Performance benchmark
│   └── setup_pklot_sample.py           # Dataset preparation
│
├── 🎨 Visualization
│   ├── generate_charts.py              # Performance charts
│   └── static/charts/                  # Generated PNG charts
│
├── 💳 Services
│   ├── payment_service.py              # Mock payment gateway
│   └── create_admin.py                 # Admin account setup
│
├── 🌐 Frontend Templates
│   ├── templates/
│   │   ├── index.html                  # Public live dashboard
│   │   ├── login.html                  # User login
│   │   ├── register.html               # User registration
│   │   ├── user_dashboard.html         # User panel
│   │   ├── book.html                   # Slot booking
│   │   ├── add_money.html              # Wallet recharge
│   │   ├── admin_login.html            # Admin login
│   │   ├── admin_dashboard.html        # Admin panel
│   │   └── api_docs.html               # API documentation
│
├── 🐳 Deployment
│   ├── Dockerfile                      # Docker image config
│   ├── docker-compose.yml              # Multi-container setup
│   ├── Procfile                        # Cloud deployment config
│   ├── requirements.txt                # Python dependencies
│   └── .gitignore                      # Git exclusions
│
└── 📁 Resources
    ├── videos/parking.mp4              # Test video
    ├── models/parking_predictor.pkl    # Trained ML model
    ├── parking_spots.pkl               # Marked spot coordinates
    ├── parking_zones.pkl               # Zone assignments
    ├── parking_history.csv             # Historical data
    └── evaluation_results.json         # Performance metrics
```

---

## 🚀 Quick Start (For Evaluators)

### **🐳 Option 1: Docker (Recommended — One Command)**

**Prerequisites:** [Docker Desktop](https://www.docker.com/products/docker-desktop/) installed

```bash
# Clone the repository
git clone https://github.com/YOUR_USERNAME/ai-smart-parking.git
cd ai-smart-parking

# Run everything (Flask + PostgreSQL + AI models)
docker-compose up --build

# Open browser
http://localhost:5000
```

✅ That's it! The entire stack runs in containers.

---

### **🐍 Option 2: Local Python Setup**

**Prerequisites:**
- Python 3.10+
- PostgreSQL 14+
- 4GB RAM minimum

```bash
# 1. Clone repository
git clone https://github.com/YOUR_USERNAME/ai-smart-parking.git
cd ai-smart-parking

# 2. Setup virtual environment
python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # Mac/Linux

# 3. Install dependencies
pip install -r requirements.txt

# 4. Setup PostgreSQL database
psql -U postgres -c "CREATE DATABASE smart_parking;"

# 5. Update config.py with your DB password
# Edit: DB_PASSWORD = "your_password"

# 6. Run complete pipeline (first time)
python run_pipeline.py

# 7. Create admin account
python create_admin.py

# 8. Start the application
python app.py

# 9. Open browser
http://localhost:5000
```

---

## 🌐 Application URLs

| URL | Description | Access |
|-----|-------------|--------|
| `/` | 🏠 Public live dashboard | Public |
| `/register` | 📝 User registration | Public |
| `/login` | 🔑 User login | Public |
| `/dashboard` | 👤 User control panel | User |
| `/book` | 🅿️ Book parking slot | User |
| `/add_money` | 💰 Wallet recharge | User |
| `/navigate_to_lot` | 🗺️ Google Maps navigation | User |
| `/admin/login` | 🛡️ Admin portal | Admin |
| `/admin/dashboard` | 📊 Admin analytics | Admin |
| `/api/docs` | 📡 API documentation | Public |

---

## 🔑 Default Credentials

### **Admin Account**
```
Username: admin
Password: admin123
```

*(Run `python create_admin.py` to create this account on first run)*

---

## 📡 REST API Endpoints

### **Public Endpoints**
| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/status` | Real-time parking status |
| GET | `/predict` | 6-hour availability forecast |
| GET | `/occupancy_pattern` | 24-hour occupancy pattern |
| GET | `/search_time_data` | Performance comparison data |
| GET | `/lpr_live` | Live LPR detections |
| GET | `/video_feed` | MJPEG live video stream |

### **User Endpoints** *(Login Required)*
| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/register` | Create user account |
| POST | `/login` | User authentication |
| POST | `/book` | Book parking slot |
| POST | `/add_money` | Wallet recharge |

### **Admin Endpoints**
| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/admin/log_vehicle` | Manual entry/exit log |
| GET | `/admin/dashboard` | Analytics dashboard |

📖 **Full API Documentation:** `/api/docs`

---

## 🎮 Setup Workflow (One-Time)

If running locally, execute these scripts in order:

```bash
python setup_pklot_sample.py      # Generate PKLot validation set
python define_parking_spots.py    # Mark spots (left-click, press 's')
python define_zones.py            # Auto-group into zones A, B, C
python generate_data.py           # Create 30-day synthetic data
python train_model.py             # Train Random Forest model
python search_time_simulation.py  # Run baseline vs AI comparison
python evaluate_detection.py      # Test detection accuracy
python evaluate_prediction.py     # Test ML model accuracy
python generate_charts.py         # Create performance charts
python create_admin.py            # Setup admin account
```

**OR run them all at once:**
```bash
python run_pipeline.py
```

---

## 🎨 Features Showcase

### 🏠 **Public Dashboard**
- 🎥 Live AI-annotated video feed
- 🟢🔴 Real-time occupancy indicators
- 📍 Smart zone recommendations
- 📊 Interactive analytics charts
- 🔮 6-hour availability forecast
- 📈 24-hour pattern visualization

### 👤 **User Features**
- 🔐 Secure registration/login
- 🅿️ One-click slot booking
- 💳 Digital wallet system
- 📜 Booking history
- 🗺️ Google Maps integration
- 📱 Mobile responsive

### 🛡️ **Admin Features**
- 📊 Live parking analytics
- 👥 User management
- 💰 Revenue tracking
- 🚗 Vehicle entry/exit logs
- 📈 Booking statistics
- 🎯 Real-time monitoring

---

## 🌍 Environmental Impact

This system contributes to sustainable urban mobility:

| Impact | Quantified Benefit |
|--------|-------------------|
| ⛽ **Fuel Saved** | Up to 85% less search time |
| 🌫️ **CO₂ Reduction** | Less idle engine running |
| 🚦 **Traffic Reduction** | Fewer cars circling for spots |
| ⏰ **Time Saved** | Drivers reach destinations faster |
| 😌 **Stress Reduction** | No more parking frustration |

---

## 📸 Demo Highlights


### Screenshots Available:
- Live dashboard with AI detection
- Multi-zone parking visualization  
- User booking flow
- Admin analytics panel
- License plate recognition
- API documentation

---

## 🧪 Testing the System

### Quick Test Sequence (5 minutes):

1. **Open** `http://localhost:5000` → See live AI detection
2. **Register** new user → Get free ₹100 wallet credit
3. **Login** → Access user dashboard
4. **Add Money** → Recharge wallet (mock payment)
5. **Book Slot** → Reserve Zone A for 1 hour
6. **Navigate** → Open Google Maps integration
7. **Admin Login** (admin/admin123) → View analytics
8. **API Docs** (`/api/docs`) → Explore REST endpoints

---

## 🐳 Docker Commands

```bash
# Start application
docker-compose up --build

# Stop application
docker-compose down

# Reset database
docker-compose down -v
docker-compose up --build

# View logs
docker-compose logs -f web

# Run inside container
docker-compose exec web bash
```

---

## 📈 Performance Benchmark

| Occupancy Level | Without AI (sec) | With AI (sec) | Reduction |
|----------------|------------------|---------------|-----------|
| 30% (Empty) | 11.4 | 9.8 | **14.2%** |
| 50% (Medium) | 15.9 | 10.2 | **35.8%** |
| 70% (Busy) | 27.9 | 10.1 | **63.9%** |
| 90% (Full) | 69.3 | 10.5 | **84.8%** |

---

## 🔮 Future Enhancements

- 📱 Native mobile app (iOS/Android)
- 🤖 IoT sensor integration
- 💳 Real payment gateway (Razorpay/Stripe)
- 🌐 Multi-language support
- 🗺️ Multiple parking lot management
- 📊 Advanced analytics with Power BI
- 🚨 SMS/Email notifications
- 🎫 QR code-based entry

---

## 🐛 Troubleshooting

### Database Connection Error
```bash
# Reset database
docker-compose down -v
docker-compose up --build
```

### Admin Login Not Working
```bash
python create_admin.py
# Use: admin / admin123
```

### Video Not Loading
```bash
# Check if videos/parking.mp4 exists
# Restart Flask app
```

---

## 👨‍💻 Author

**Sneha R**  

---

## 📄 License

MIT License — Free for educational and commercial use.

---

## 🙏 Acknowledgments

- **Ultralytics** for YOLOv8
- **EasyOCR** for plate recognition
- **PKLot Dataset** for validation
- **Flask Community** for web framework
- **UN Sustainable Development Goals** for inspiration

---

## ⭐ Show Your Support

If you found this project useful, please consider:
- ⭐ Starring this repository
- 🍴 Forking and contributing
- 📢 Sharing with others
- 💬 Providing feedback

---

<div align="center">

### 🚀 Built with passion for a smarter, greener future 🌍

**Made with ❤️ using Python, AI, and lots of ☕**

</div>
