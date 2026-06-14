from flask import Flask, render_template, Response, jsonify, request, redirect, url_for, flash, session
from flask_login import LoginManager, login_user, logout_user, login_required, current_user
import cv2
import pickle
import pandas as pd
import json
import uuid
from datetime import datetime, timedelta
from ultralytics import YOLO

import os
from config import Config
from lpr_service import detect_plates_in_frame, process_plate_detection, get_lpr_state
from payment_service import payment_gateway
from models import db, User, Booking, VehicleLog, Admin

app = Flask(__name__)
app.config.from_object(Config)

# Initialize database
db.init_app(app)

# Initialize Login Manager
login_manager = LoginManager()
login_manager.init_app(app)
login_manager.login_view = 'login'


@login_manager.user_loader
def load_user(user_id):
    return User.query.get(int(user_id))


# Load AI models
model = YOLO("yolov8n.pt")

with open("parking_spots.pkl", "rb") as f:
    parking_spots = pickle.load(f)

with open("parking_zones.pkl", "rb") as f:
    zones = pickle.load(f)

with open("models/parking_predictor.pkl", "rb") as f:
    predictor = pickle.load(f)

with open("search_time_results.json", "r") as f:
    search_time_data_list = json.load(f)

evaluation_metrics = {}
if os.path.exists("evaluation_results.json"):
    with open("evaluation_results.json", "r") as f:
        evaluation_metrics = json.load(f)

VEHICLE_CLASSES = [2, 3, 5, 7]
TOTAL_SPOTS = len(parking_spots)
ZONE_COLORS = {"A": (255, 200, 0), "B": (0, 200, 255), "C": (200, 0, 255)}

status = {"available": 0, "occupied": 0, "total": TOTAL_SPOTS, "zones": {}}


def check_occupancy(spot, detections):
    sx, sy, sw, sh = spot
    for x1, y1, x2, y2 in detections:
        ix1 = max(sx, x1)
        iy1 = max(sy, y1)
        ix2 = min(sx + sw, x2)
        iy2 = min(sy + sh, y2)
        if ix1 < ix2 and iy1 < iy2:
            return True
    return False


def log_plate_to_db(plate, action, conf):
    """Helper to log plate detection to database"""
    with app.app_context():
        log = VehicleLog(
            license_plate=plate,
            action=action,
            confidence=conf
        )
        db.session.add(log)
        db.session.commit()


def generate_frames():
    cap = cv2.VideoCapture("videos/parking.mp4")
    lpr_check_counter = 0
    
    while True:
        ret, frame = cap.read()
        if not ret:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            continue

        results = model(frame, verbose=False)

        # Run LPR every 30 frames (reduce CPU load)
        lpr_check_counter += 1
        if lpr_check_counter >= 30:
            lpr_check_counter = 0
            try:
                plates = detect_plates_in_frame(frame)
                if plates:
                    process_plate_detection(plates, log_callback=log_plate_to_db)
            except Exception as e:
                print(f"LPR error: {e}")

        detections = []
        for r in results:
            for box in r.boxes:
                cls = int(box.cls[0])
                if cls in VEHICLE_CLASSES:
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    detections.append((x1, y1, x2, y2))

        zone_status = {}
        total_occupied = 0
        total_available = 0

        for zone_name, zone_spots in zones.items():
            z_occupied = 0
            z_available = 0
            for spot in zone_spots:
                sx, sy, sw, sh = spot
                occupied = check_occupancy(spot, detections)
                color = (0, 0, 255) if occupied else (0, 255, 0)
                if occupied:
                    z_occupied += 1
                else:
                    z_available += 1
                cv2.rectangle(frame, (sx, sy), (sx + sw, sy + sh), color, 2)
                cv2.putText(frame, zone_name, (sx, sy - 5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                            ZONE_COLORS.get(zone_name, (255, 255, 255)), 2)

            zone_status[zone_name] = {
                "available": z_available,
                "occupied": z_occupied,
                "total": z_available + z_occupied
            }
            total_occupied += z_occupied
            total_available += z_available

        status["available"] = total_available
        status["occupied"] = total_occupied
        status["zones"] = zone_status

        cv2.putText(frame, f"Available: {total_available}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        cv2.putText(frame, f"Occupied: {total_occupied}", (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

        _, buffer = cv2.imencode('.jpg', frame)
        frame_bytes = buffer.tobytes()
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')


# ============ PUBLIC ROUTES ============

@app.route('/')
def home():
    return render_template("index.html")


@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')


@app.route('/status')
def get_status():
    return jsonify(status)


@app.route('/predict')
def predict():
    now = datetime.now()
    predictions = []
    for i in range(1, 7):
        future = now + timedelta(hours=i)
        hour = future.hour
        weekday = future.weekday()
        features = pd.DataFrame([[hour, weekday]], columns=["hour", "weekday"])
        pred_occupied = int(predictor.predict(features)[0])
        pred_available = TOTAL_SPOTS - pred_occupied
        predictions.append({
            "time": future.strftime("%H:00"),
            "occupied": pred_occupied,
            "available": pred_available
        })
    return jsonify(predictions)


@app.route('/search_time_data')
def search_time_endpoint():
    return jsonify(search_time_data_list)


@app.route('/metrics')
def get_metrics():
    return jsonify(evaluation_metrics)


@app.route('/occupancy_pattern')
def occupancy_pattern():
    pattern = []
    for hour in range(24):
        weekday = datetime.now().weekday()
        features = pd.DataFrame([[hour, weekday]], columns=["hour", "weekday"])
        occupied = int(predictor.predict(features)[0])
        pattern.append({
            "hour": f"{hour:02d}:00",
            "occupied": occupied,
            "available": TOTAL_SPOTS - occupied
        })
    return jsonify(pattern)


@app.route('/lpr_live')
def lpr_live():
    return jsonify(get_lpr_state())

@app.route('/api/docs')
def api_docs():
    return render_template('api_docs.html')


# ============ USER AUTH ROUTES ============

@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        name = request.form['name']
        email = request.form['email']
        phone = request.form['phone']
        password = request.form['password']
        license_plate = request.form.get('license_plate', '')
        
        if User.query.filter_by(email=email).first():
            flash('Email already registered!', 'error')
            return redirect(url_for('register'))
        
        new_user = User(
            name=name,
            email=email,
            phone=phone,
            license_plate=license_plate.upper()
        )
        new_user.set_password(password)
        db.session.add(new_user)
        db.session.commit()
        
        flash('Registration successful! Please login.', 'success')
        return redirect(url_for('login'))
    
    return render_template('register.html')


@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        email = request.form['email']
        password = request.form['password']
        
        user = User.query.filter_by(email=email).first()
        if user and user.check_password(password):
            login_user(user)
            flash(f'Welcome back, {user.name}!', 'success')
            return redirect(url_for('dashboard'))
        flash('Invalid email or password', 'error')
    
    return render_template('login.html')


@app.route('/logout')
@login_required
def logout():
    logout_user()
    flash('Logged out successfully', 'success')
    return redirect(url_for('home'))


@app.route('/dashboard')
@login_required
def dashboard():
    user_bookings = Booking.query.filter_by(user_id=current_user.id).order_by(Booking.booking_time.desc()).all()
    return render_template('user_dashboard.html', bookings=user_bookings)


# ============ BOOKING ROUTES ============

@app.route('/book', methods=['GET', 'POST'])
@login_required
def book_slot():
    if request.method == 'POST':
        zone = request.form['zone']
        duration = float(request.form['duration'])
        rate_per_hour = 20.0
        amount = duration * rate_per_hour
        
        if current_user.wallet_balance < amount:
            flash(f'Insufficient balance! Need Rs.{amount}, you have Rs.{current_user.wallet_balance}', 'error')
            return redirect(url_for('book_slot'))
        
        spot_index = 0
        start_time = datetime.utcnow()
        end_time = start_time + timedelta(hours=duration)
        
        booking = Booking(
            user_id=current_user.id,
            zone=zone,
            spot_index=spot_index,
            start_time=start_time,
            end_time=end_time,
            duration_hours=duration,
            amount_paid=amount,
            status='active',
            payment_status='paid'
        )
        
        current_user.wallet_balance -= amount
        db.session.add(booking)
        db.session.commit()
        
        flash(f'Booking confirmed in Zone {zone}! Amount: Rs.{amount}', 'success')
        return redirect(url_for('dashboard'))
    
    return render_template('book.html', zones=list(zones.keys()))


# ============ PAYMENT ROUTES ============

@app.route('/add_money', methods=['GET', 'POST'])
@login_required
def add_money():
    if request.method == 'POST':
        amount = float(request.form['amount'])
        if amount < 10 or amount > 10000:
            flash('Amount must be between Rs.10 and Rs.10,000', 'error')
            return redirect(url_for('add_money'))
        
        order = payment_gateway.create_order(amount)
        verify = payment_gateway.verify_payment(order['order_id'], f"pay_{uuid.uuid4().hex[:8]}")
        
        if verify['verified']:
            current_user.wallet_balance += amount
            db.session.commit()
            flash(f'Rs.{amount} added! New balance: Rs.{current_user.wallet_balance}', 'success')
            return redirect(url_for('dashboard'))
    
    return render_template('add_money.html')


@app.route('/navigate_to_lot')
@login_required
def navigate_to_lot():
    lat, lng = 19.0760, 72.8777  # Mumbai coordinates
    maps_url = f"https://www.google.com/maps/dir/?api=1&destination={lat},{lng}&travelmode=driving"
    return redirect(maps_url)


# ============ ADMIN ROUTES ============

@app.route('/admin/login', methods=['GET', 'POST'])
def admin_login():
    if request.method == 'POST':
        username = request.form['username']
        password = request.form['password']
        
        admin = Admin.query.filter_by(username=username).first()
        if admin and admin.check_password(password):
            session['admin_id'] = admin.id
            flash('Admin login successful!', 'success')
            return redirect(url_for('admin_dashboard'))
        flash('Invalid admin credentials', 'error')
    
    return render_template('admin_login.html')


@app.route('/admin/logout')
def admin_logout():
    session.pop('admin_id', None)
    return redirect(url_for('admin_login'))


@app.route('/admin/dashboard')
def admin_dashboard():
    if 'admin_id' not in session:
        return redirect(url_for('admin_login'))
    
    total_users = User.query.count()
    total_bookings = Booking.query.count()
    active_bookings = Booking.query.filter_by(status='active').count()
    total_revenue = db.session.query(db.func.sum(Booking.amount_paid)).scalar() or 0
    
    recent_users = User.query.order_by(User.created_at.desc()).limit(5).all()
    recent_bookings = Booking.query.order_by(Booking.booking_time.desc()).limit(10).all()
    recent_logs = VehicleLog.query.order_by(VehicleLog.timestamp.desc()).limit(10).all()
    
    return render_template('admin_dashboard.html',
                           total_users=total_users,
                           total_bookings=total_bookings,
                           active_bookings=active_bookings,
                           total_revenue=total_revenue,
                           recent_users=recent_users,
                           recent_bookings=recent_bookings,
                           recent_logs=recent_logs,
                           total_spots=TOTAL_SPOTS,
                           live_status=status)


@app.route('/admin/log_vehicle', methods=['POST'])
def log_vehicle():
    data = request.json
    log = VehicleLog(
        license_plate=data['plate'].upper(),
        action=data['action'],
        zone=data.get('zone', 'A'),
        confidence=data.get('confidence', 0.9)
    )
    db.session.add(log)
    db.session.commit()
    return jsonify({'status': 'logged', 'id': log.id})


if __name__ == '__main__':
    with app.app_context():
        db.create_all()
        print("✅ Database tables ready!")
    app.run(debug=True, host='0.0.0.0', port=5000)