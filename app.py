import cv2
import os
import time
import numpy as np
from flask import Flask, request, render_template, Response, jsonify
from datetime import date, datetime
import pandas as pd
import joblib

app = Flask(__name__)
nimgs = 10
datetoday = date.today().strftime("%d_%m_%y")

ATTENDANCE_DIR = 'Attendance'
FACES_DIR = 'static/faces'
STATIC_DIR = 'static'
MODEL_XML_PATH = "trainer.yml"

LABELS_PATH = os.path.join(STATIC_DIR, 'labels.pkl')
attendance_file = os.path.join(ATTENDANCE_DIR, f'Attendance-{datetoday}.csv')

os.makedirs(ATTENDANCE_DIR, exist_ok=True)
os.makedirs(STATIC_DIR, exist_ok=True)
os.makedirs(FACES_DIR, exist_ok=True)

# Initialize CSV file if not exists
if not os.path.isfile(attendance_file):
    with open(attendance_file, 'w') as f:
        f.write('Name,Roll,Time,Status\n')

# ========= Face Detection (DNN with fallback to Haar) =========
DNN_PROTO = 'deploy.prototxt'
DNN_MODEL = 'res10_300x300_ssd_iter_140000.caffemodel'
use_dnn = os.path.isfile(DNN_PROTO) and os.path.isfile(DNN_MODEL)
if use_dnn:
    face_net = cv2.dnn.readNetFromCaffe(DNN_PROTO, DNN_MODEL)
else:
    # Fallback to Haar (use OpenCV's built-in path)
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    if face_cascade.empty():
        raise FileNotFoundError("Haarcascade not found. Install OpenCV data or provide DNN model files.")

def totalreg():
    # Count registered users (folders inside static/faces)
    return len([d for d in os.listdir(FACES_DIR) if os.path.isdir(os.path.join(FACES_DIR, d))])

def detect_faces(img):
    """Return list of (x, y, w, h) face boxes."""
    if img is None or img.size == 0:
        return []
    h, w = img.shape[:2]
    if use_dnn:
        blob = cv2.dnn.blobFromImage(cv2.resize(img, (300, 300)), 1.0, (300, 300),
                                     (104.0, 177.0, 123.0))
        face_net.setInput(blob)
        detections = face_net.forward()
        boxes = []
        for i in range(0, detections.shape[2]):
            conf = detections[0, 0, i, 2]
            if conf > 0.6:
                box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
                x1, y1, x2, y2 = box.astype(int)
                x, y = max(0, x1), max(0, y1)
                x2, y2 = min(w - 1, x2), min(h - 1, y2)
                boxes.append((x, y, x2 - x, y2 - y))
        return boxes
    else:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.2, 5, minSize=(60, 60))
        return faces

# ========= Face Recognition (LBPH) =========
# Requires: pip install opencv-contrib-python
def init_or_load_recognizer():
    # NOTE: cv2.face is provided by opencv-contrib-python
    recognizer = cv2.face.LBPHFaceRecognizer_create()
    labels_map = {}
    if os.path.isfile(MODEL_XML_PATH) and os.path.isfile(LABELS_PATH):
        recognizer.read(MODEL_XML_PATH)
        labels_map = joblib.load(LABELS_PATH)
        return recognizer, labels_map
    else:
        return None, {}

recognizer, labels_map = init_or_load_recognizer()

def train_model():
    """Train LBPH recognizer from images in static/faces/<name_roll>/*.jpg"""
    faces = []
    labels = []
    label_id_map = {}   # name_roll -> numeric_id
    next_id = 0

    user_folders = [d for d in os.listdir(FACES_DIR) if os.path.isdir(os.path.join(FACES_DIR, d))]
    for user in user_folders:
        user_folder = os.path.join(FACES_DIR, user)
        if user not in label_id_map:
            label_id_map[user] = next_id
            next_id += 1
        numeric_label = label_id_map[user]

        for imgname in os.listdir(user_folder):
            imgpath = os.path.join(user_folder, imgname)
            img = cv2.imread(imgpath, cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue
            # Standardize size for LBPH consistency
            face_resized = cv2.resize(img, (200, 200))
            faces.append(face_resized)
            labels.append(numeric_label)

    if len(faces) == 0:
        return False

    recognizer_local = cv2.face.LBPHFaceRecognizer_create(radius=2, neighbors=16, grid_x=8, grid_y=8)
    recognizer_local.train(faces, np.array(labels))

    # Save model & labels
    recognizer_local.write(MODEL_XML_PATH)
    joblib.dump(label_id_map, LABELS_PATH)

    # Refresh globals
    global recognizer, labels_map
    recognizer = recognizer_local
    labels_map = label_id_map
    return True

def predict_identity(face_bgr):
    """Return 'name_roll' or 'Unknown' + confidence based on LBPH prediction."""
    if recognizer is None or not labels_map:
        return "Unknown", 100.0

    gray = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2GRAY)
    face_resized = cv2.resize(gray, (200, 200))
    label_id, confidence = recognizer.predict(face_resized)
    # Lower confidence is better for LBPH; typical threshold ~80–110
    inv_map = {v: k for k, v in labels_map.items()}
    name_roll = inv_map.get(label_id, "Unknown")
    if confidence < 85:  # tighten/relax depending on your data
        return name_roll, confidence
    else:
        return "Unknown", confidence

# ========= Uniform Detection (HSV, example for blue uniform) =========
def is_wearing_uniform(body_img):
    if body_img is None or body_img.size == 0:
        return False

    hsv_img = cv2.cvtColor(body_img, cv2.COLOR_BGR2HSV)

    # Example: blue & navy blue (adjust to your uniform color)
    lower_blue_1 = np.array([90, 50, 50])
    upper_blue_1 = np.array([130, 255, 255])

    lower_blue_2 = np.array([100, 60, 40])
    upper_blue_2 = np.array([140, 255, 200])

    mask1 = cv2.inRange(hsv_img, lower_blue_1, upper_blue_1)
    mask2 = cv2.inRange(hsv_img, lower_blue_2, upper_blue_2)
    mask = cv2.bitwise_or(mask1, mask2)

    uniform_area = cv2.countNonZero(mask)
    total_area = mask.shape[0] * mask.shape[1]
    if total_area == 0:
        return False
    percentage = (uniform_area / float(total_area)) * 100.0

    return percentage > 15  # tune threshold to your camera/uniform

# ========= Attendance Helpers =========
def extract_attendance():
    if os.path.exists(attendance_file):
        df = pd.read_csv(attendance_file)
        # Ensure consistent dtypes
        if 'Roll' in df.columns:
            df['Roll'] = df['Roll'].astype(str)

            if 'Status' in df.columns:
                df['Status'] = df['Status'].astype(str)
        names = df['Name'].tolist() if 'Name' in df.columns else []
        rolls = df['Roll'].tolist() if 'Roll' in df.columns else []
        times = df['Time'].tolist() if 'Time' in df.columns else []
        statuses = df.get('Status', pd.Series(['Absent'] * len(df))).tolist()
        l = len(df)
        return names, rolls, times, statuses, l
    else:
        return [], [], [], [], 0

def already_marked(roll_str):
    """Check if a roll is already marked today."""
    if os.path.exists(attendance_file):
        df = pd.read_csv(attendance_file)
        if 'Roll' in df.columns:
            df['Roll'] = df['Roll'].astype(str)
            return roll_str in df['Roll'].values
    return False

def add_attendance(name_roll, status):
    """
    name_roll format: 'username_userid'
    Writes single entry per roll per day.
    """
    parts = name_roll.split('_')
    if len(parts) < 2:
        return
    username = "_".join(parts[:-1])
    userid = parts[-1]
    roll_str = str(userid)

    if already_marked(roll_str):
        return

    current_time = datetime.now().strftime("%H:%M:%S")
    with open(attendance_file, 'a') as f:
        f.write(f'{username},{roll_str},{current_time},{status}\n')

# ========= MJPEG Video Stream for Web =========
def generate_frames():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        # Try DirectShow on Windows if needed
        cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    try:
        while True:
            success, frame = cap.read()
            if not success:
                break
            ret, buffer = cv2.imencode('.jpg', frame)
            if not ret:
                continue
            frame_bytes = buffer.tobytes()
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
    finally:
        cap.release()

# ========= Routes =========
@app.route('/')
def home():
    names, rolls, times, statuses, l = extract_attendance()
    return render_template('home.html',
                           names=names, rolls=rolls, times=times, statuses=statuses,
                           l=l, totalreg=totalreg(), datetoday=datetoday, mess=None)

@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/start', methods=['GET'])
def start():
    # Check recognizer model exists
    if recognizer is None or not labels_map:
        names, rolls, times, statuses, l = extract_attendance()
        return render_template('home.html',
                               names=names, rolls=rolls, times=times, statuses=statuses,
                               l=l, totalreg=totalreg(), datetoday=datetoday,
                               mess='No trained model found. Please add a new face to train.')

    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap = cv2.VideoCapture(0)

    while True:
        ret, frame = cap.read()
        if not ret or frame is None or frame.size == 0:
            continue

        faces = detect_faces(frame)
        for (x, y, w, h) in faces:
            # Face ROI & draw
            x2, y2 = x + w, y + h
            cv2.rectangle(frame, (x, y), (x2, y2), (86, 32, 251), 2)
            cv2.rectangle(frame, (x, y - 40), (x2, y), (86, 32, 251), -1)

            face_roi = frame[y:y2, x:x2]
            # Predict identity
            person, conf = predict_identity(face_roi)

            # Body ROI just below face
            H, W = frame.shape[:2]
            body_y_start = y2
            body_y_end = min(y2 + int(h * 2.0), H)  # tune multiplier based on camera framing
            body_x_start = x
            body_x_end = x2

            body_region = frame[body_y_start:body_y_end, body_x_start:body_x_end]
            cv2.rectangle(frame, (body_x_start, body_y_start), (body_x_end, body_y_end), (0, 255, 0), 2)

            if person != "Unknown":
                if is_wearing_uniform(body_region):
                    # Recognized + Uniform OK => Present
                    add_attendance(person, "Present")
                    cv2.putText(frame, f'{person} - Uniform Detected', (x + 5, y - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                else:
                    # Recognized but no uniform => Absent
                    add_attendance(person, "Absent")
                    cv2.putText(frame, f'{person} - No Uniform', (x + 5, y - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            else:
                cv2.putText(frame, 'Face not recognized', (x + 5, y - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        cv2.imshow('Attendance (Press ESC to close)', frame)
        key = cv2.waitKey(1) & 0xFF
        if key == 27:  # ESC to exit
            break

    cap.release()
    cv2.destroyAllWindows()

    names, rolls, times, statuses, l = extract_attendance()
    return render_template('attendance.html', names=names, rolls=rolls, times=times, statuses=statuses, l=l)

@app.route('/mark_attendance', methods=['POST'])
def mark_attendance():
    """
    Web-button route: capture a short burst from webcam, try to recognize + uniform detect,
    mark attendance once, and return JSON (no OpenCV window).
    """
    if recognizer is None or not labels_map:
        return jsonify({"status": "error", "message": "No trained model found. Please add a new user first."}), 400

    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap = cv2.VideoCapture(0)

    start_time = time.time()
    marked_message = None

    while time.time() - start_time < 8:  # try for up to ~8 seconds
        ret, frame = cap.read()
        if not ret:
            continue

        faces = detect_faces(frame)
        for (x, y, w, h) in faces:
            face_roi = frame[y:y+h, x:x+w]
            person, conf = predict_identity(face_roi)

            # Body region below face (same as /start)
            H, W = frame.shape[:2]
            y2 = y + h
            body_y_start = y2
            body_y_end = min(y2 + int(h * 2.0), H)
            body_region = frame[body_y_start:body_y_end, x:x+w]

            if person != "Unknown":
                if is_wearing_uniform(body_region):
                    add_attendance(person, "Present")
                    marked_message = f"{person} - Uniform Detected. Marked Present."
                else:
                    add_attendance(person, "Absent")
                    marked_message = f"{person} - No Uniform. Marked Absent."
                break  # mark once

        if marked_message:
            break

    cap.release()

    if marked_message:
        return jsonify({"status": "success", "message": marked_message})
    else:
        return jsonify({"status": "error", "message": "No known face detected. Try again."}), 404

@app.route('/add', methods=['GET', 'POST'])
def add():
    if request.method == 'POST':
        newusername = request.form['newusername'].strip()
        newuserid = request.form['newuserid'].strip()
        if not newusername or not newuserid:
            names, rolls, times, statuses, l = extract_attendance()
            return render_template('home.html',
                                   names=names, rolls=rolls, times=times, statuses=statuses,
                                   l=l, totalreg=totalreg(), datetoday=datetoday,
                                   mess='Please provide both Name and Roll.')

        user_dirname = f'{newusername}_{newuserid}'
        userimagefolder = os.path.join(FACES_DIR, user_dirname)
        os.makedirs(userimagefolder, exist_ok=True)

        cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
        if not cap.isOpened():
            cap = cv2.VideoCapture(0)

        i = 0
        while True:
            ret, frame = cap.read()
            if not ret or frame is None or frame.size == 0:
                continue

            faces = detect_faces(frame)
            for (x, y, w, h) in faces:
                x2, y2 = x + w, y + h
                cv2.rectangle(frame, (x, y), (x2, y2), (255, 0, 20), 2)
                cv2.putText(frame, f'Images Captured: {i}/{nimgs}', (30, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 20), 2, cv2.LINE_AA)

                face = frame[y:y2, x:x2]
                face_resized = cv2.resize(face, (200, 200))  # match training size (LBPH uses gray)
                face_gray = cv2.cvtColor(face_resized, cv2.COLOR_BGR2GRAY)

                if i < nimgs:
                    name = f'{newusername}_{newuserid}_{i}.jpg'
                    cv2.imwrite(os.path.join(userimagefolder, name), face_gray)
                    i += 1

            cv2.imshow('Adding new User (ESC to stop)', frame)
            key = cv2.waitKey(1) & 0xFF
            if key == 27 or i >= nimgs:  # ESC to exit or enough images
                break

        cap.release()
        cv2.destroyAllWindows()

        # Train model after capturing
        trained = train_model()
        names, rolls, times, statuses, l = extract_attendance()
        if not trained:
            return render_template('home.html',
                                   names=names, rolls=rolls, times=times, statuses=statuses,
                                   l=l, totalreg=totalreg(), datetoday=datetoday,
                                   mess='No images found to train. Please try adding again.')
        else:
            return render_template('home.html',
                                   names=names, rolls=rolls, times=times, statuses=statuses,
                                   l=l, totalreg=totalreg(), datetoday=datetoday,
                                   mess='Training complete! You can start attendance now.')

    # GET
    names, rolls, times, statuses, l = extract_attendance()
    return render_template('home.html',
                           names=names, rolls=rolls, times=times, statuses=statuses,
                           l=l, totalreg=totalreg(), datetoday=datetoday, mess=None)

@app.route('/attendance_table')
def attendance_table():
    names, rolls, times, statuses, l = extract_attendance()
    return render_template('attendance.html', names=names, rolls=rolls, times=times, statuses=statuses, l=l)

if __name__ == '__main__':
   
    app.run(debug=True)
