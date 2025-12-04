Robust Face Recognition System:

A real-time, high-accuracy face recognition system built with Python. It uses InsightFace (ArcFace) for state-of-the-art face embeddings and OpenCV for video processing.

Unlike basic tutorials, this project implements Multi-Shot Registration (averaging multiple angles of your face) and uses the enterprise-grade buffalo_l model to ensure it works even in difficult lighting or side profiles.

# Features

High Accuracy: Uses the buffalo_l (ResNet50) model instead of lightweight mobile models.

Robust Registration: Captures 5 different frames during registration and creates an "average" face embedding to reduce false negatives.

Real-Time Performance: Optimized to run on standard CPUs using ONNX Runtime.

Persistence: Automatically saves registered users to faces_v2.pkl so you don't lose data on restart.

Visual Feedback: Color-coded bounding boxes (Green = Known, Red = Unknown) with confidence percentages.

# Prerequisites

Python: Version 3.10 or 3.11 is recommended (simplifies installation).

OS: Windows, Linux, or macOS.

Webcam: Any standard USB webcam.

# Important for Windows Users

This project relies on InsightFace, which requires C++ compilation. You must have:
Microsoft Visual C++ 14.0 or greater.

Download Visual Studio Build Tools.

Install the "Desktop development with C++" workload.

# Installation

Clone or Download this project folder.

Create a Virtual Environment (Recommended):

python -m venv venv
# Activate it:

# Windows:
.\venv\Scripts\activate

# Mac/Linux:
source venv/bin/activate


# Install Dependencies:

pip install -r requirements.txt


# Usage

Run the script:

python robust_face_rec.py


Note: The first run will download the buffalo_l model (approx. 300MB). This may take a minute.

# Controls:

r: Press to Register a new user.

Look at the terminal, type the name, and press Enter.

Look at the camera and move your head slightly while it captures 5 samples.

q: Press to Quit the program.

# Configuration

You can adjust the settings at the top of robust_face_rec.py:

# Use 'buffalo_s' if 'buffalo_l' is too slow for your computer
MODEL_NAME = 'buffalo_l' 

# 0.60 is strict (high security). Lower to 0.50 for easier recognition.
SIMILARITY_THRESHOLD = 0.60 


# Project Structure

robust_face_rec.py: The main application code.

faces_v2.pkl: The database file where user embeddings are stored (created automatically).

requirements.txt: List of Python libraries required.

# Troubleshooting

Error: "Microsoft Visual C++ 14.0 is required"

See the "Prerequisites" section above. You must install the C++ Build Tools.

Error: "cv2.imshow... function is not implemented"

You have the "headless" version of OpenCV. Fix it by running:

pip uninstall opencv-python-headless
pip install opencv-python


# Laggy Video?

If your computer is older, switch MODEL_NAME to 'buffalo_s' in the code. It is faster but slightly less accurate.