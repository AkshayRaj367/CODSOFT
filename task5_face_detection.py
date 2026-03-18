"""
TASK 5: FACE DETECTION AND RECOGNITION
CodSoft AI Internship Project
Author: Akshay Raj

Modes:
  1. Detect faces in a static image
  2. Detect faces in live webcam feed
  3. Register a face (add to known faces)
  4. Recognize faces (webcam — identifies known people)

Uses:
  - OpenCV DNN (Caffe model) for robust face detection
  - face_recognition library (dlib deep metric embeddings) for recognition

Install:
  pip install opencv-python face-recognition numpy imutils pillow
  # On Linux: sudo apt install build-essential cmake libdlib-dev

  The DNN model files are downloaded automatically if missing.
"""

import os
import cv2
import numpy as np
import pickle
import urllib.request
from pathlib import Path

# face_recognition wraps dlib's ResNet-34 trained on LFW
try:
    import face_recognition
    FR_AVAILABLE = True
except ImportError:
    FR_AVAILABLE = False
    print("  ⚠️  face_recognition not installed. Recognition features disabled.")


# ─────────────────────────────────────────────
#  Config
# ─────────────────────────────────────────────

KNOWN_FACES_FILE  = "known_faces.pkl"
KNOWN_FACES_DIR   = "known_faces/"
CONF_THRESHOLD    = 0.6

# OpenCV DNN Caffe face detector
PROTO_URL  = ("https://raw.githubusercontent.com/opencv/opencv/master/"
              "samples/dnn/face_detector/deploy.prototxt")
MODEL_URL  = ("https://github.com/opencv/opencv_3rdparty/raw/dnn_samples_face_detector_20170830/"
              "res10_300x300_ssd_iter_140000.caffemodel")
PROTO_PATH = "deploy.prototxt"
MODEL_PATH = "res10_300x300_ssd_iter_140000.caffemodel"


# ─────────────────────────────────────────────
#  Download Model Files
# ─────────────────────────────────────────────

def download_model():
    if not os.path.exists(PROTO_PATH):
        print("  ↓ Downloading prototxt...")
        urllib.request.urlretrieve(PROTO_URL, PROTO_PATH)
    if not os.path.exists(MODEL_PATH):
        print("  ↓ Downloading Caffe model (~10 MB)...")
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
    print("  ✅ Model files ready.")


# ─────────────────────────────────────────────
#  Face Detection  (DNN-based)
# ─────────────────────────────────────────────

def load_detector():
    download_model()
    net = cv2.dnn.readNetFromCaffe(PROTO_PATH, MODEL_PATH)
    return net


def detect_faces(net, frame: np.ndarray):
    """Returns list of (x1, y1, x2, y2, confidence) for detected faces."""
    h, w = frame.shape[:2]
    blob = cv2.dnn.blobFromImage(
        cv2.resize(frame, (300, 300)), 1.0,
        (300, 300), (104.0, 177.0, 123.0)
    )
    net.setInput(blob)
    detections = net.forward()

    faces = []
    for i in range(detections.shape[2]):
        conf = detections[0, 0, i, 2]
        if conf < CONF_THRESHOLD:
            continue
        box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
        x1, y1, x2, y2 = box.astype(int)
        # Clamp to frame
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)
        faces.append((x1, y1, x2, y2, float(conf)))
    return faces


def draw_detections(frame: np.ndarray, faces: list, names: list = None):
    for i, (x1, y1, x2, y2, conf) in enumerate(faces):
        name  = names[i] if names else "Unknown"
        color = (0, 200, 0) if name != "Unknown" else (0, 0, 220)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        label = f"{name}  {conf:.0%}"
        cv2.rectangle(frame, (x1, y1 - 24), (x2, y1), color, -1)
        cv2.putText(frame, label, (x1 + 4, y1 - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
    return frame


# ─────────────────────────────────────────────
#  Face Recognition  (face_recognition / dlib)
# ─────────────────────────────────────────────

def load_known_faces() -> tuple:
    """Returns (encodings_list, names_list)."""
    if os.path.exists(KNOWN_FACES_FILE):
        with open(KNOWN_FACES_FILE, "rb") as f:
            data = pickle.load(f)
        return data["encodings"], data["names"]
    return [], []


def save_known_faces(encodings: list, names: list):
    with open(KNOWN_FACES_FILE, "wb") as f:
        pickle.dump({"encodings": encodings, "names": names}, f)


def register_face(name: str, image_path: str):
    """Add a person's face encoding to the known faces database."""
    if not FR_AVAILABLE:
        print("  ❌ face_recognition not installed.")
        return

    img = face_recognition.load_image_file(image_path)
    encs = face_recognition.face_encodings(img)
    if not encs:
        print("  ⚠️  No face found in the image. Please use a clear frontal photo.")
        return

    known_encs, known_names = load_known_faces()
    known_encs.append(encs[0])
    known_names.append(name)
    save_known_faces(known_encs, known_names)
    print(f"  ✅ '{name}' registered successfully. Total: {len(known_names)} face(s).")


def recognize_faces(frame_rgb: np.ndarray, known_encs: list, known_names: list) -> list:
    """Returns list of name strings parallel to face_recognition.face_locations."""
    if not FR_AVAILABLE or not known_encs:
        return []

    # Downsample for speed
    small = cv2.resize(frame_rgb, (0, 0), fx=0.5, fy=0.5)
    locations = face_recognition.face_locations(small, model="hog")
    encodings = face_recognition.face_encodings(small, locations)

    names = []
    for enc in encodings:
        matches   = face_recognition.compare_faces(known_encs, enc, tolerance=0.50)
        distances = face_recognition.face_distance(known_encs, enc)
        best_idx  = np.argmin(distances) if distances.size > 0 else -1

        if best_idx >= 0 and matches[best_idx]:
            names.append(known_names[best_idx])
        else:
            names.append("Unknown")
    return names


# ─────────────────────────────────────────────
#  Mode 1: Detect in Static Image
# ─────────────────────────────────────────────

def detect_image(image_path: str):
    net   = load_detector()
    frame = cv2.imread(image_path)
    if frame is None:
        print(f"  ❌ Could not read image: {image_path}")
        return

    faces  = detect_faces(net, frame)
    result = draw_detections(frame.copy(), faces)

    print(f"  Detected {len(faces)} face(s) in '{image_path}'")
    out_path = "detected_" + os.path.basename(image_path)
    cv2.imwrite(out_path, result)
    print(f"  ✅ Saved to {out_path}")
    cv2.imshow("Face Detection", result)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


# ─────────────────────────────────────────────
#  Mode 2: Live Webcam Detection
# ─────────────────────────────────────────────

def live_detection():
    net  = load_detector()
    cap  = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("  ❌ Webcam not found.")
        return

    print("  📹 Live detection started. Press 'Q' to quit.")
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        faces  = detect_faces(net, frame)
        output = draw_detections(frame, faces)
        cv2.putText(output, f"Faces: {len(faces)}", (10, 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 200, 0), 2)
        cv2.imshow("Live Face Detection  |  Q=quit", output)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


# ─────────────────────────────────────────────
#  Mode 3: Live Webcam Recognition
# ─────────────────────────────────────────────

def live_recognition():
    if not FR_AVAILABLE:
        print("  ❌ face_recognition not installed. Cannot run recognition.")
        return

    net  = load_detector()
    known_encs, known_names = load_known_faces()
    if not known_encs:
        print("  ⚠️  No known faces. Register faces first using --register.")
        return

    cap  = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("  ❌ Webcam not found.")
        return

    print(f"  🔍 Recognition started. Known: {known_names}. Press 'Q' to quit.")
    frame_count = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        faces = detect_faces(net, frame)

        # Run recognition every 3 frames for performance
        if frame_count % 3 == 0:
            rec_names = recognize_faces(rgb, known_encs, known_names)
        else:
            rec_names = ["Unknown"] * len(faces)

        # Pad / trim names to match detected faces count
        while len(rec_names) < len(faces):
            rec_names.append("Unknown")

        output = draw_detections(frame, faces, names=rec_names)
        cv2.imshow("Face Recognition  |  Q=quit", output)
        frame_count += 1

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


# ─────────────────────────────────────────────
#  CLI
# ─────────────────────────────────────────────

def main():
    import sys

    print("\n" + "=" * 55)
    print("    👤  Face Detection & Recognition System  👤")
    print("=" * 55)
    print("  Usage:")
    print("    python task5_face_detection.py                  → Live Detection")
    print("    python task5_face_detection.py --image img.jpg  → Static Image")
    print("    python task5_face_detection.py --recognize      → Live Recognition")
    print("    python task5_face_detection.py --register <name> <img.jpg>")
    print()

    args = sys.argv[1:]

    if not args:
        live_detection()

    elif args[0] == "--image" and len(args) >= 2:
        detect_image(args[1])

    elif args[0] == "--register" and len(args) >= 3:
        register_face(args[1], args[2])

    elif args[0] == "--recognize":
        live_recognition()

    else:
        print("  ⚠️  Unknown arguments. Running live detection by default.")
        live_detection()


if __name__ == "__main__":
    main()
