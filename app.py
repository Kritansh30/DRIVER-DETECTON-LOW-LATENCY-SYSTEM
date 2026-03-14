import argparse
import math
import platform
import sys
import threading
import time

import cv2
import mediapipe as mp
import numpy as np

try:
    import winsound
except ImportError:
    winsound = None


LEFT_EYE = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [362, 385, 387, 263, 373, 380]


def euclidean_distance(point_a, point_b):
    return math.dist(point_a, point_b)


def eye_aspect_ratio(landmarks, eye_indices):
    p1 = landmarks[eye_indices[0]]
    p2 = landmarks[eye_indices[1]]
    p3 = landmarks[eye_indices[2]]
    p4 = landmarks[eye_indices[3]]
    p5 = landmarks[eye_indices[4]]
    p6 = landmarks[eye_indices[5]]

    vertical_1 = euclidean_distance(p2, p6)
    vertical_2 = euclidean_distance(p3, p5)
    horizontal = euclidean_distance(p1, p4)

    if horizontal == 0:
        return 0.0

    return (vertical_1 + vertical_2) / (2.0 * horizontal)


def normalized_landmarks(face_landmarks, frame_width, frame_height):
    return np.array(
        [(int(point.x * frame_width), int(point.y * frame_height)) for point in face_landmarks.landmark]
    )


class AlarmPlayer:
    def __init__(self, frequency=2200, duration_ms=400, min_beeps=5, gap_seconds=0.1):
        self.frequency = frequency
        self.duration_ms = duration_ms
        self.min_beeps = min_beeps
        self.gap_seconds = gap_seconds
        self._running = False
        self._thread = None

    def start(self):
        if self._running:
            return
        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self):
        return

    def _loop(self):
        for _ in range(self.min_beeps):
            if winsound and platform.system() == "Windows":
                winsound.Beep(self.frequency, self.duration_ms)
            else:
                print("\a", end="", flush=True)
                time.sleep(self.duration_ms / 1000.0)
            time.sleep(self.gap_seconds)
        self._running = False


def draw_eye_contours(frame, landmarks):
    for eye in (LEFT_EYE, RIGHT_EYE):
        eye_points = landmarks[eye]
        cv2.polylines(frame, [eye_points.reshape((-1, 1, 2))], True, (0, 255, 255), 1)


def put_status(frame, ear, eyes_closed_for, threshold, alarm_on):
    status_color = (0, 255, 0)
    status_text = "ALERT"

    if alarm_on:
        status_color = (0, 0, 255)
        status_text = "DROWSINESS DETECTED"
    elif eyes_closed_for > 0:
        status_color = (0, 165, 255)
        status_text = "EYES CLOSED"

    cv2.putText(frame, f"State: {status_text}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, status_color, 2)
    cv2.putText(frame, f"EAR: {ear:.3f}", (20, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    cv2.putText(
        frame,
        f"Threshold: {threshold:.3f}",
        (20, 105),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2,
    )
    cv2.putText(
        frame,
        f"Closed for: {eyes_closed_for:.1f}s",
        (20, 135),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2,
    )


def parse_args():
    parser = argparse.ArgumentParser(description="Live driver drowsiness detection with webcam and alarm.")
    parser.add_argument("--camera", type=int, default=0, help="Webcam index.")
    parser.add_argument(
        "--camera-backend",
        choices=["auto", "dshow", "msmf"],
        default="auto",
        help="Camera backend to use on Windows. Try dshow if no window appears.",
    )
    parser.add_argument(
        "--ear-threshold",
        type=float,
        default=0.23,
        help="Eye aspect ratio threshold below which eyes are considered closed.",
    )
    parser.add_argument(
        "--closed-seconds",
        type=float,
        default=1.8,
        help="Trigger alarm when eyes remain closed this long.",
    )
    parser.add_argument(
        "--min-detection-confidence",
        type=float,
        default=0.5,
        help="MediaPipe face detection confidence.",
    )
    parser.add_argument(
        "--min-tracking-confidence",
        type=float,
        default=0.5,
        help="MediaPipe face tracking confidence.",
    )
    parser.add_argument("--debug", action="store_true", help="Print startup and camera diagnostics.")
    return parser.parse_args()


def debug_log(enabled, message):
    if enabled:
        print(message, flush=True)


def get_capture_backend(name):
    if platform.system() != "Windows":
        return cv2.CAP_ANY

    backend_map = {
        "auto": cv2.CAP_ANY,
        "dshow": cv2.CAP_DSHOW,
        "msmf": cv2.CAP_MSMF,
    }
    return backend_map[name]


def open_camera(camera_index, backend_name, debug):
    backend = get_capture_backend(backend_name)
    debug_log(debug, f"Opening camera index {camera_index} with backend '{backend_name}'.")
    cap = cv2.VideoCapture(camera_index, backend)
    if cap.isOpened():
        return cap

    if backend_name == "auto" and platform.system() == "Windows":
        for fallback_name in ("dshow", "msmf"):
            fallback_backend = get_capture_backend(fallback_name)
            debug_log(debug, f"Retrying camera with fallback backend '{fallback_name}'.")
            cap = cv2.VideoCapture(camera_index, fallback_backend)
            if cap.isOpened():
                return cap

    return cap


def main():
    args = parse_args()
    debug_log(args.debug, "Starting drowsiness detector.")
    cap = open_camera(args.camera, args.camera_backend, args.debug)
    if not cap.isOpened():
        raise RuntimeError(
            "Could not open webcam. Try a different camera index with --camera or try --camera-backend dshow."
        )

    ok, preview_frame = cap.read()
    if not ok or preview_frame is None:
        cap.release()
        raise RuntimeError("Camera opened, but no frames were received. Another app may be using the webcam.")

    window_name = "Driver Drowsiness Detection"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    debug_log(args.debug, "Camera frame received. Display window created.")

    mp_face_mesh = mp.solutions.face_mesh
    alarm = AlarmPlayer()
    eyes_closed_since = None
    drowsiness_event_active = False

    with mp_face_mesh.FaceMesh(
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=args.min_detection_confidence,
        min_tracking_confidence=args.min_tracking_confidence,
    ) as face_mesh:
        while True:
            if preview_frame is not None:
                frame = preview_frame
                ok = True
                preview_frame = None
            else:
                ok, frame = cap.read()
                if not ok:
                    print("Failed to read frame from webcam.", file=sys.stderr, flush=True)
                    break

            frame = cv2.flip(frame, 1)
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            result = face_mesh.process(rgb_frame)

            alarm_on = False
            avg_ear = 0.0
            closed_duration = 0.0

            if result.multi_face_landmarks:
                face_landmarks = result.multi_face_landmarks[0]
                frame_h, frame_w = frame.shape[:2]
                landmarks = normalized_landmarks(face_landmarks, frame_w, frame_h)

                left_ear = eye_aspect_ratio(landmarks, LEFT_EYE)
                right_ear = eye_aspect_ratio(landmarks, RIGHT_EYE)
                avg_ear = (left_ear + right_ear) / 2.0
                draw_eye_contours(frame, landmarks)

                if avg_ear < args.ear_threshold:
                    if eyes_closed_since is None:
                        eyes_closed_since = time.time()
                    closed_duration = time.time() - eyes_closed_since
                    if closed_duration >= args.closed_seconds:
                        if not drowsiness_event_active:
                            alarm.start()
                            drowsiness_event_active = True
                        alarm_on = True
                else:
                    eyes_closed_since = None
                    drowsiness_event_active = False
            else:
                eyes_closed_since = None
                drowsiness_event_active = False
                cv2.putText(
                    frame,
                    "Face not detected",
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.9,
                    (0, 165, 255),
                    2,
                )

            if eyes_closed_since is not None and not alarm_on:
                closed_duration = time.time() - eyes_closed_since

            put_status(frame, avg_ear, closed_duration, args.ear_threshold, alarm_on)
            cv2.imshow(window_name, frame)

            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q")):
                break

    alarm.stop()
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
