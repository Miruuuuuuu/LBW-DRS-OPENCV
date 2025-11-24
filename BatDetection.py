import os
import sys
import argparse
import urllib.request
import cv2
from ultralytics import YOLO

# --------------------------
# Load YOLOv8 model (require local weights or internet to download)
# --------------------------
DEFAULT_WEIGHTS = "yolov8n.pt"
DEFAULT_WEIGHTS_URL = "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8n.pt"

def download_weights(url: str, dest: str) -> bool:
    """Attempt to download weights; return True on success."""
    try:
        print(f"Attempting to download weights from {url} -> {dest}")
        urllib.request.urlretrieve(url, dest)
        print("Download finished.")
        return True
    except Exception as e:
        print("Automatic download failed:", e)
        return False

def create_csrt_tracker():
    # Create CSRT tracker with compatibility for different OpenCV builds
    if hasattr(cv2, 'TrackerCSRT_create'):
        return cv2.TrackerCSRT_create()
    if hasattr(cv2, 'legacy') and hasattr(cv2.legacy, 'TrackerCSRT_create'):
        return cv2.legacy.TrackerCSRT_create()
    raise RuntimeError('CSRT tracker not available. Install opencv-contrib-python.')

def parse_args():
    p = argparse.ArgumentParser(description='Bat detection+tracking using YOLOv8 + OpenCV tracker')
    p.add_argument('--weights', '-w', default=DEFAULT_WEIGHTS, help='Path to weights (.pt)')
    p.add_argument('--video', '-v', default='BallDetection.mp4', help='Path to input video')
    p.add_argument('--download', action='store_true', help='Attempt to auto-download weights if missing')
    return p.parse_args()

args = parse_args()
WEIGHTS = args.weights

if not os.path.exists(WEIGHTS):
    if args.download:
        ok = download_weights(DEFAULT_WEIGHTS_URL, WEIGHTS)
        if not ok:
            print(f"Failed to download '{WEIGHTS}'. Please download manually and place it here:")
            print(DEFAULT_WEIGHTS_URL)
            sys.exit(1)
    else:
        print(f"Model weights '{WEIGHTS}' not found in the working directory.")
        print("Either run with --download to attempt an automatic download, or manually download:")
        print(DEFAULT_WEIGHTS_URL)
        print("(Powershell example:) Invoke-WebRequest -Uri <url> -OutFile .\\yolov8n.pt")
        sys.exit(1)

model = YOLO(WEIGHTS)  # Pretrained YOLOv8

VIDEO_PATH = args.video
# Resolve relative video path relative to script directory so running from workspace root still works
if not os.path.isabs(VIDEO_PATH):
    script_dir = os.path.dirname(os.path.abspath(__file__))
    VIDEO_PATH = os.path.join(script_dir, VIDEO_PATH)

if not os.path.exists(VIDEO_PATH):
    print(f"Video file '{VIDEO_PATH}' not found. Place the video in the script folder or pass --video <path>.")
    sys.exit(1)

# --------------------------
# Video input
# --------------------------
cap = cv2.VideoCapture(VIDEO_PATH)
tracker = None
init_once = False

while True:
    ret, frame = cap.read()
    if not ret:
        break

    if not init_once:
        # --------------------------
        # Step 1: Detection using YOLO
        # --------------------------
        results = model.predict(frame, imgsz=640, conf=0.5)  # conf = confidence threshold

        if results:
            # Filter detections for 'bat' class
            for r in results[0].boxes:
                cls_id = int(r.cls[0])
                if cls_id == 0:  # Assuming bat class is 0 in your dataset
                    x1, y1, x2, y2 = map(int, r.xyxy[0])
                    w, h = x2 - x1, y2 - y1

                    # --------------------------
                    # Step 2: Initialize Tracker
                    # --------------------------
                    tracker = create_csrt_tracker()
                    tracker.init(frame, (x1, y1, w, h))
                    init_once = True
                    break
    else:
        # --------------------------
        # Step 3: Tracking
        # --------------------------
        success, box = tracker.update(frame)
        if success:
            x, y, w, h = [int(v) for v in box]
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
        else:
            # Tracker lost bat, re-detect
            init_once = False
    resize_frame= cv2.resize(frame,(0,0),fx=0.5,fy=0.5)
    cv2.imshow("Bat Tracking", resize_frame)
    if cv2.waitKey(1) & 0xFF == 27:  # ESC to exit
        break

cap.release()
cv2.destroyAllWindows()
