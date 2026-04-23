# 🎓 Face and Uniform Recognition Attendance System

### 🚀 Face Recognition + Uniform Detection (Real-Time AI Monitoring)

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.9+-blue.svg" />
  <img src="https://img.shields.io/badge/Flask-Web%20Framework-black.svg" />
  <img src="https://img.shields.io/badge/OpenCV-Computer%20Vision-green.svg" />
  <img src="https://img.shields.io/badge/TensorFlow-Deep%20Learning-orange.svg" />
  <img src="https://img.shields.io/badge/Status-In%20Progress-yellow.svg" />
</p>

---

## 📌 Overview
This project is an automated attendance system that uses **face recognition** and **uniform detection** to mark attendance in real-time.  
It reduces manual effort and improves accuracy in attendance tracking.

### 🎯 Core Modules
- Face Recognition  
- Uniform Compliance Detection  
- Flask Web Dashboard  

---

## 🎥 Demo Preview
*(Add your demo.gif in the root folder and it will display here)*

<p align="center">
  <img src="demo.gif" width="700"/>
</p>

---

## 🧠 Key Features
- ✅ Real-time face detection using OpenCV  
- ✅ Deep learning-based face recognition  
- ✅ Uniform compliance verification  
- ✅ Automated attendance logging (CSV)  
- ✅ Flask-based web dashboard  
- ✅ Modular and scalable architecture  

---

## 🏗️ System Architecture


Webcam Input
↓
Face Detection (OpenCV)
↓
Face Recognition (CNN / FaceNet)
↓
Uniform Detection Model
↓
Attendance Stored (CSV)
↓
Displayed on Flask Dashboard


---

## 🛠️ Tech Stack
- Python  
- Flask  
- OpenCV  
- TensorFlow / Keras  
- FaceNet  
- HTML / CSS  

---

## 📂 Project Structure


cutm-attendance-system/
│
├── app.py
├── facerecognition.py
├── uniformdetection.py
├── face_cnn.py
├── train.py
├── train_model.py
├── facenet.py
│
├── templates/
│ ├── home.html
│ └── attendance.html
│
├── static/
├── deploy.prototxt
├── haarcascade_frontalface_default.xml
├── labels.txt
├── requirements.txt
└── README.md


---

## ⚙️ Installation & Setup

### 1️⃣ Clone Repository
```bash
git clone https://github.com/Raushan0001/cutm-attendance-system.git
cd cutm-attendance-system
2️⃣ Create Virtual Environment
python -m venv venv

Activate:

Windows
venv\Scripts\activate
Mac/Linux
source venv/bin/activate
3️⃣ Install Dependencies
pip install -r requirements.txt
4️⃣ Download Trained Models

Large trained models are not included due to GitHub size limits.

👉 Add your Google Drive link here:

[Download Models](your-link-here)

Place models in the required directories before running.

5️⃣ Run the Application
python app.py

Open in browser:

http://127.0.0.1:5000/
🎯 Real-World Applications
Smart Classroom Automation
College Attendance Management
Campus Security Monitoring
Uniform Policy Enforcement
🚧 Project Status

This project is currently in progress.

Face recognition module implemented
Working on improving accuracy and real-time performance
👨‍💻 Author

Raushan Kumar
B.Tech CSE (Data Science)
Centurion University of Technology and Management

🔗 GitHub: https://github.com/Raushan0001

⭐ Support

If you found this project useful, please give it a ⭐ on GitHub!
