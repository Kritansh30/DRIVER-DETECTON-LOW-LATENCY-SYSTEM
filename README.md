# Driver Drowsiness Detection Low Latency System

Real-time driver drowsiness detection using webcam footage, MediaPipe Face Mesh, computer vision eye-state analysis, and an audible alert system.

## Overview

This project monitors a live camera feed, tracks facial landmarks, calculates the eye aspect ratio (EAR), and detects prolonged eye closure as a sign of drowsiness. When the configured threshold is crossed, the system raises an alarm.

## Features

- Real-time webcam-based monitoring
- MediaPipe Face Mesh landmark detection
- Eye aspect ratio based drowsiness detection
- Audible alert for sustained eye closure
- On-screen status display for debugging and tuning
- Separate test files for camera, MediaPipe, and alarm verification

## Project Files

- `app.py` - main drowsiness detection application
- `test_opencv_camera.py` - verifies webcam capture and OpenCV display
- `test_mediapipe_face_mesh.py` - verifies MediaPipe face landmark detection
- `test_alarm.py` - verifies the audio alert logic
- `requirements.txt` - Python dependencies

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Use the virtual environment Python for all commands. Your system-wide `mediapipe` installation may expose a different API and break `FaceMesh`.

## Step-By-Step Testing

Test the webcam and OpenCV window:

```bash
.venv\Scripts\python test_opencv_camera.py --camera-backend dshow
```

Test MediaPipe Face Mesh:

```bash
.venv\Scripts\python test_mediapipe_face_mesh.py --camera-backend dshow
```

Test the alarm sound:

```bash
.venv\Scripts\python test_alarm.py
```

## Run The Full Project

```bash
.venv\Scripts\python app.py --debug --camera-backend dshow
```

Optional tuning:

```bash
.venv\Scripts\python app.py --debug --camera-backend dshow --ear-threshold 0.26 --closed-seconds 0.6
```

## Detection Logic

1. Capture live frames from the webcam.
2. Detect face landmarks using MediaPipe Face Mesh.
3. Extract eye landmark points for both eyes.
4. Compute the eye aspect ratio for each frame.
5. Mark the driver as drowsy if the eyes remain closed below the threshold for the configured duration.
6. Trigger the alarm for the detected drowsiness event.

## Controls

- Press `q` to quit
- Press `Esc` to quit

## Notes

- The default threshold may need tuning depending on lighting, face angle, and camera quality.
- The current implementation is rule-based computer vision, not a trained deep learning model.
- On Windows, the alert uses `winsound.Beep`.
