# 🎓 CUTM Smart Attendance System

### 🚀 Face Recognition + Uniform Detection (Real-Time AI Monitoring)

```{=html}
<p align="center">
```
`<img src="https://img.shields.io/badge/Python-3.9+-blue.svg" />`{=html}
`<img src="https://img.shields.io/badge/Flask-Web%20Framework-black.svg" />`{=html}
`<img src="https://img.shields.io/badge/OpenCV-Computer%20Vision-green.svg" />`{=html}
`<img src="https://img.shields.io/badge/TensorFlow-Deep%20Learning-orange.svg" />`{=html}
`<img src="https://img.shields.io/badge/Status-Active-success.svg" />`{=html}
```{=html}
</p>
```

------------------------------------------------------------------------

## 📌 Overview

An AI-powered real-time attendance system that automates classroom
attendance using:

-   🎯 Face Recognition\
-   👕 Uniform Compliance Detection\
-   🌐 Flask Web Dashboard

This system combines Deep Learning, Computer Vision, and Web Development
to create a smart and scalable academic monitoring solution.

------------------------------------------------------------------------

## 🎥 Demo Preview

(Add your demo.gif file in the project root folder and update below)

```{=html}
<p align="center">
```
`<img src="demo.gif" width="700"/>`{=html}
```{=html}
</p>
```

------------------------------------------------------------------------

## 🧠 Key Features

✅ Real-time face detection using OpenCV\
✅ Deep Learning-based face recognition\
✅ Uniform compliance verification\
✅ Automated attendance logging (CSV-based)\
✅ Flask-based web dashboard\
✅ Modular and scalable architecture

------------------------------------------------------------------------

## 🏗️ System Architecture

Webcam Input\
↓\
Face Detection (OpenCV / SSD)\
↓\
Face Recognition (CNN / FaceNet)\
↓\
Uniform Detection Model\
↓\
Attendance Marked (CSV)\
↓\
Displayed on Flask Dashboard

------------------------------------------------------------------------

## 🛠️ Tech Stack

-   Python\
-   Flask\
-   OpenCV\
-   TensorFlow / Keras\
-   FaceNet\
-   HTML / CSS

------------------------------------------------------------------------

## 📂 Project Structure

cutm-attendance-system/\
│\
├── app.py\
├── facerecognition.py\
├── uniformdetection.py\
├── face_cnn.py\
├── train.py\
├── train_model.py\
├── facenet.py\
│\
├── templates/\
│ ├── home.html\
│ └── attendance.html\
│\
├── static/\
├── deploy.prototxt\
├── haarcascade_frontalface_default.xml\
├── labels.txt\
├── requirements.txt\
└── README.md

------------------------------------------------------------------------

## ⚙️ Installation & Setup

### 1️⃣ Clone Repository

git clone https://github.com/Raushan0001/cutm-attendance-system.git\
cd cutm-attendance-system

------------------------------------------------------------------------

### 2️⃣ Create Virtual Environment

python -m venv mvenv

Activate:

Windows\
mvenv`\Scripts`{=tex}`\activate  `{=tex}

Mac/Linux\
source mvenv/bin/activate

------------------------------------------------------------------------

### 3️⃣ Install Dependencies

pip install -r requirements.txt

------------------------------------------------------------------------

### 4️⃣ Download Trained Models

Large trained models are not included due to GitHub size limits.

(Add your Google Drive model link here)

Place them in the appropriate directories before running.

------------------------------------------------------------------------

### 5️⃣ Run the Application

python app.py

Open in browser:

http://127.0.0.1:5000/

------------------------------------------------------------------------

## 🎯 Real-World Applications

-   Smart Classroom Automation\
-   College Attendance Management\
-   Campus Security Monitoring\
-   Uniform Policy Enforcement

------------------------------------------------------------------------

## 👨‍💻 Author

Raushan Kumar\
B.Tech CSE (Data Science)\
Centurion University of Technology and Management

GitHub: https://github.com/Raushan0001

------------------------------------------------------------------------

## ⭐ Support

If you found this project useful, please consider giving it a star on
GitHub.
