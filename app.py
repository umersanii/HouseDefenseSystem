import os
import time
import threading
from pathlib import Path
import cv2
import numpy as np
import face_recognition
from flask import Flask, Response, render_template_string
from ultralytics import YOLO

app = Flask(__name__)

RTSP_URL = "rtsp://admin:FGVWNX@192.168.1.12:554/Streaming/Channels/102"
os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp"

model = YOLO("yolov8n.pt")
model.fuse()

# ---------------------------------------------------------------------------
# Face recognition — load all images from faces/ at startup
# Name each file after the person, e.g. faces/sani.jpg
# ---------------------------------------------------------------------------
FACES_DIR = Path("faces")
FACES_DIR.mkdir(exist_ok=True)

SNAPSHOTS_DIR = Path("snapshots")
SNAPSHOTS_DIR.mkdir(exist_ok=True)

SNAPSHOT_COOLDOWN = 60  # seconds between snapshots for unknown persons
_last_snapshot_time = 0.0

_known_encodings: list = []
_known_names: list[str] = []

for _img_path in sorted(FACES_DIR.glob("*.[jp][pn]g")):
    _img = face_recognition.load_image_file(str(_img_path))
    _encs = face_recognition.face_encodings(_img)
    if _encs:
        _known_encodings.append(_encs[0])
        _known_names.append(_img_path.stem)
        print(f"[faces] loaded: {_img_path.stem}")
    else:
        print(f"[faces] no face found in {_img_path.name} — skipping")


def identify_face(rgb_crop: np.ndarray) -> str:
    """Return the matched name, or 'unknown' if no match."""
    locs = face_recognition.face_locations(rgb_crop, model="hog")
    if not locs or not _known_encodings:
        return "unknown"
    encs = face_recognition.face_encodings(rgb_crop, locs)
    for enc in encs:
        dists = face_recognition.face_distance(_known_encodings, enc)
        best = int(np.argmin(dists))
        if dists[best] < 0.5:          # lower = stricter match
            return _known_names[best]
    return "unknown"

HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>House Defense System</title>
  <style>
    * { margin: 0; padding: 0; box-sizing: border-box; }
    body {
      background: #0a0a0a;
      color: #e0e0e0;
      font-family: 'Segoe UI', monospace;
      display: flex;
      flex-direction: column;
      align-items: center;
      min-height: 100vh;
      padding: 24px;
    }
    header {
      width: 100%;
      max-width: 960px;
      display: flex;
      justify-content: space-between;
      align-items: center;
      margin-bottom: 20px;
    }
    h1 { font-size: 1.1rem; letter-spacing: 0.15em; color: #aaa; text-transform: uppercase; }
    .badge {
      display: flex;
      align-items: center;
      gap: 8px;
      font-size: 0.8rem;
      color: #4ade80;
    }
    .dot {
      width: 8px; height: 8px;
      border-radius: 50%;
      background: #4ade80;
      animation: pulse 2s infinite;
    }
    @keyframes pulse {
      0%, 100% { opacity: 1; }
      50% { opacity: 0.3; }
    }
    .cam-wrap {
      width: 100%;
      max-width: 960px;
      border: 1px solid #222;
      border-radius: 8px;
      overflow: hidden;
      background: #111;
    }
    .cam-wrap img { width: 100%; display: block; }
    footer { margin-top: 16px; font-size: 0.75rem; color: #444; }
  </style>
</head>
<body>
  <header>
    <h1>House Defense System</h1>
    <span class="badge"><span class="dot"></span>LIVE &nbsp;|&nbsp; YOLOv8n</span>
  </header>
  <div class="cam-wrap">
    <img src="/stream" alt="Camera feed" />
  </div>
  <footer>CAM-01 &nbsp;|&nbsp; {{ url }}</footer>
</body>
</html>"""


class Camera:
    def __init__(self, url):
        self.url = url
        self.frame = None
        self.lock = threading.Lock()
        self._event = threading.Event()
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        delay = 1
        while True:
            cap = cv2.VideoCapture(self.url, cv2.CAP_FFMPEG)
            if not cap.isOpened():
                time.sleep(delay)
                delay = min(delay * 2, 30)
                continue
            delay = 1
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                with self.lock:
                    self.frame = frame
                self._event.set()
            cap.release()
            time.sleep(2)

    def get_new(self, timeout=1.0):
        """Block until a new frame arrives, then return it."""
        self._event.wait(timeout)
        self._event.clear()
        with self.lock:
            return None if self.frame is None else self.frame.copy()


camera = Camera(RTSP_URL)

PERSON_CLASS = 0  # COCO class id for "person"


def generate_frames():
    global _last_snapshot_time
    prev_time = time.time()

    while True:
        frame = camera.get_new(timeout=1.0)
        if frame is None:
            continue

        results = model(frame, imgsz=320, conf=0.5, classes=[PERSON_CLASS], verbose=False)[0]
        out = frame.copy()
        unknown_detected = False

        for box in results.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])

            # crop person region and identify
            crop_rgb = cv2.cvtColor(frame[y1:y2, x1:x2], cv2.COLOR_BGR2RGB)
            name = identify_face(crop_rgb)

            color = (0, 255, 0) if name != "unknown" else (0, 0, 255)
            cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
            cv2.putText(out, name, (x1, y1 - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

            if name == "unknown":
                unknown_detected = True

        now = time.time()
        if unknown_detected and (now - _last_snapshot_time) >= SNAPSHOT_COOLDOWN:
            _last_snapshot_time = now
            ts = time.strftime("%Y%m%d_%H%M%S")
            cv2.imwrite(str(SNAPSHOTS_DIR / f"unknown_{ts}.jpg"), out)
            print(f"[snapshot] saved unknown_{ts}.jpg")

        now = time.time()
        fps = 1.0 / max(now - prev_time, 1e-6)
        prev_time = now
        cv2.putText(out, f"FPS {fps:.1f}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

        _, jpeg = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, 75])
        yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n"
               + jpeg.tobytes() + b"\r\n")


@app.route("/")
def index():
    return render_template_string(HTML, url=RTSP_URL.split("@")[-1])


@app.route("/stream")
def stream():
    return Response(
        generate_frames(),
        mimetype="multipart/x-mixed-replace; boundary=frame",
    )


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5005, threaded=True)
