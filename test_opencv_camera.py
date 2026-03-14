import argparse
import platform

import cv2


def parse_args():
    parser = argparse.ArgumentParser(description="Standalone OpenCV webcam test.")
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

    ok, frame = cap.read()
    if not ok or frame is None:
        cap.release()
        raise RuntimeError("Webcam opened, but no frame was received.")

    print("Camera opened successfully. Press q or Esc to quit.", flush=True)
    window_name = "OpenCV Camera Test"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

    while True:
        ok, frame = cap.read()
        if not ok:
            print("Failed to read frame from webcam.", flush=True)
            break

        cv2.putText(frame, "OpenCV camera test", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
        cv2.imshow(window_name, frame)

        key = cv2.waitKey(1) & 0xFF
        if key in (27, ord("q")):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
