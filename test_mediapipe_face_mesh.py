import argparse
import platform

import cv2
import mediapipe as mp


def parse_args():
    parser = argparse.ArgumentParser(description="Standalone MediaPipe Face Mesh webcam test.")
    parser.add_argument("--camera", type=int, default=0, help="Webcam index.")
    parser.add_argument(
        "--camera-backend",
        choices=["auto", "dshow", "msmf"],
        default="auto",
        help="Camera backend to use on Windows.",
    )
    return parser.parse_args()


def get_capture_backend(name):
    if platform.system() != "Windows":
        return cv2.CAP_ANY

    backend_map = {
        "auto": cv2.CAP_ANY,
        "dshow": cv2.CAP_DSHOW,
        "msmf": cv2.CAP_MSMF,
    }
    return backend_map[name]


def main():
    args = parse_args()
    backend = get_capture_backend(args.camera_backend)
    print(f"Opening camera {args.camera} with backend '{args.camera_backend}'...", flush=True)

    cap = cv2.VideoCapture(args.camera, backend)
    if not cap.isOpened():
        raise RuntimeError("Could not open webcam.")

    mp_face_mesh = mp.solutions.face_mesh
    mp_drawing = mp.solutions.drawing_utils
    drawing_spec = mp_drawing.DrawingSpec(thickness=1, circle_radius=1)

    window_name = "MediaPipe Face Mesh Test"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

    with mp_face_mesh.FaceMesh(
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    ) as face_mesh:
        print("MediaPipe Face Mesh is running. Press q or Esc to quit.", flush=True)

        while True:
            ok, frame = cap.read()
            if not ok:
                print("Failed to read frame from webcam.", flush=True)
                break

            frame = cv2.flip(frame, 1)
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            result = face_mesh.process(rgb_frame)

            if result.multi_face_landmarks:
                for face_landmarks in result.multi_face_landmarks:
                    mp_drawing.draw_landmarks(
                        image=frame,
                        landmark_list=face_landmarks,
                        connections=mp_face_mesh.FACEMESH_TESSELATION,
                        landmark_drawing_spec=None,
                        connection_drawing_spec=drawing_spec,
                    )
                cv2.putText(
                    frame,
                    "Face detected",
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.0,
                    (0, 255, 0),
                    2,
                )
            else:
                cv2.putText(
                    frame,
                    "No face detected",
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.0,
                    (0, 165, 255),
                    2,
                )

            cv2.imshow(window_name, frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q")):
                break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
