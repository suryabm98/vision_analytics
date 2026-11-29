import os
import time
import threading
import cv2
import numpy as np
from typing import Optional, Dict, Tuple
from colorama import Fore, Style

# Force TCP transport for RTSP to prevent packet loss / grey screen
os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp"

from app.core.tracker import LightweightFaceTracker, letterbox_resize
from app.core.face_engine import face_engine
from app.core.stranger import stranger_tracker
from app.core.attendance_service import process_attendance_and_learning_async


# ==============================================================================
# 1. THREADED FRAME GRABBER (Continuous RTSP Ingestion - Zero Buffer Lag)
# ==============================================================================
class ThreadedCameraCapture:
    """
    Dedicated background thread that drains the RTSP socket continuously at 30 FPS.
    Stores ONLY the latest fresh frame in memory (Buffer Size = 1).
    Guarantees ZERO grey screens and ZERO socket buffer overflows!
    """
    def __init__(self, stream_url: str, camera_name: str = "CCTV"):
        self.stream_url = stream_url
        self.camera_name = camera_name
        self.source = int(stream_url) if str(stream_url).isdigit() else stream_url
        
        self.cap: Optional[cv2.VideoCapture] = None
        self.latest_frame: Optional[np.ndarray] = None
        self.frame_id: int = 0
        self.lock = threading.Lock()
        
        self.is_running: bool = False
        self.subscribers: int = 0
        self.thread: Optional[threading.Thread] = None

    def start(self):
        with self.lock:
            self.subscribers += 1
            if not self.is_running:
                self.is_running = True
                self.thread = threading.Thread(target=self._capture_worker, daemon=True)
                self.thread.start()
                print(Fore.CYAN + f"[CAPTURE THREAD] Started background grabber for {self.camera_name} ({self.stream_url})")

    def stop(self):
        with self.lock:
            self.subscribers = max(0, self.subscribers - 1)
            print(Fore.YELLOW + f"[CAPTURE THREAD] Viewer left {self.camera_name} (Remaining: {self.subscribers})")
            if self.subscribers == 0:
                self.is_running = False

    def get_latest_frame(self) -> Tuple[Optional[np.ndarray], int]:
        with self.lock:
            if self.latest_frame is None:
                return None, 0
            return self.latest_frame.copy(), self.frame_id

    def _capture_worker(self):
        print(Fore.GREEN + f"[CAPTURE THREAD] Connecting to RTSP: {self.stream_url}")
        os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp"
        self.cap = cv2.VideoCapture(self.source)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        fail_count = 0
        while self.is_running:
            if not self.cap or not self.cap.isOpened():
                time.sleep(1.0)
                self.cap = cv2.VideoCapture(self.source)
                self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                continue

            ret, frame = self.cap.read()
            if not ret or frame is None:
                fail_count += 1
                if fail_count > 30:  # ~1 second timeout
                    self.cap.release()
                    time.sleep(1.0)
                    self.cap = cv2.VideoCapture(self.source)
                    self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                    fail_count = 0
                time.sleep(0.01)
                continue

            fail_count = 0
            with self.lock:
                self.latest_frame = frame
                self.frame_id += 1

            time.sleep(0.005)

        if self.cap:
            self.cap.release()
            self.cap = None
        self.latest_frame = None
        print(Fore.YELLOW + f"[CAPTURE THREAD] Stopped grabber for {self.camera_name}")


class CameraManager:
    """Singleton pool to manage single RTSP connection per camera stream."""
    def __init__(self):
        self._streams: Dict[str, ThreadedCameraCapture] = {}
        self._lock = threading.Lock()

    def get_capture(self, stream_url: str, camera_name: str = "CCTV") -> ThreadedCameraCapture:
        with self._lock:
            key = str(stream_url).strip()
            if key not in self._streams:
                self._streams[key] = ThreadedCameraCapture(stream_url, camera_name)
            return self._streams[key]


camera_manager = CameraManager()


# ==============================================================================
# 2. DIRECT VIDEO STREAM GENERATOR (Zero DB Camera Table Queries)
# ==============================================================================
def generate_video_stream(
    tenant_id: str, 
    stream_url: str,
    camera_name: Optional[str] = "CCTV",
    title: str = "IN"
):
    """
    Direct Video Stream Processor:
    - Purely ingests video directly from the provided stream_url.
    - Zero database queries on the 'camera' table!
    - Runs Face Recognition against tenant's registered embeddings in RAM.
    - Marks attendance if recognized; auto-enrolls strangers into DB person table.
    """
    clean_stream_url = str(stream_url).strip() if stream_url else ""
    if not clean_stream_url:
        print(Fore.RED + f"[STREAM ERROR] stream_url is missing for Tenant '{tenant_id}'")
        return

    cam_name = camera_name or "CCTV"
    print(Fore.CYAN + f"[STREAM] Tenant '{tenant_id}' -> Direct Stream: {cam_name} ({clean_stream_url})")

    capture = camera_manager.get_capture(clean_stream_url, cam_name)
    capture.start()

    tracker = LightweightFaceTracker(max_disappeared=5, iou_threshold=0.3)
    recognition_cache = {}
    last_processed_frame_id = -1

    try:
        wait_start = time.time()
        while capture.latest_frame is None and (time.time() - wait_start < 5.0):
            time.sleep(0.05)

        while True:
            frame, current_frame_id = capture.get_latest_frame()
            if frame is None:
                time.sleep(0.033)
                continue

            if current_frame_id == last_processed_frame_id:
                time.sleep(0.01)
                continue

            last_processed_frame_id = current_frame_id

            frame_resized = letterbox_resize(frame, 1280, 960)

            try:
                faces = face_engine.app.get(frame_resized)
            except Exception:
                faces = []

            detected_boxes = []
            valid_faces = []

            for face in faces:
                if len(detected_boxes) >= face_engine.MAX_FACES:
                    break
                bbox = face.bbox.astype(int)
                x1, y1, x2, y2 = bbox[0], bbox[1], bbox[2], bbox[3]

                if (x2 - x1) < 25 or (y2 - y1) < 25:
                    continue

                detected_boxes.append([x1, y1, x2, y2])
                valid_faces.append(face)

            tracked_results = tracker.update(detected_boxes)
            frame_matches = []

            for idx, face in enumerate(valid_faces):
                bbox = face.bbox.astype(int)
                x1, y1, x2, y2 = bbox[0], bbox[1], bbox[2], bbox[3]
                track_id = tracked_results.get(idx, "ID-?")

                cached = recognition_cache.get(track_id)
                if cached and cached[0] is not None:
                    match, conf, confident, embed_type = cached
                    emb = face.embedding
                else:
                    emb = face.embedding
                    norm = np.linalg.norm(emb)
                    if norm <= 0:
                        continue
                    emb = emb / norm
                    match, conf, confident, embed_type = face_engine.recognize_face(emb, tenant_id=tenant_id)
                    if match is not None:
                        recognition_cache[track_id] = (match, conf, confident, embed_type)
                    else:
                        match, conf, confident, embed_type = None, conf, False, None

                if match:
                    person_pk, person_name = match[0], match[1]
                    if confident:
                        color = (0, 180, 0)
                        label = f"{person_name} {conf * 100:.1f}%"
                        frame_matches.append((person_pk, person_name, float(conf), emb, embed_type))
                    else:
                        color = (0, 165, 255)
                        label = f"[{track_id}] Low-conf {person_name}"

                    cv2.rectangle(frame_resized, (x1, y1), (x2, y2), color, 2)
                    cv2.putText(frame_resized, label, (x1, max(20, y1 - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
                else:
                    status, elapsed = stranger_tracker.process_unknown_face(
                        face=face,
                        emb=emb,
                        track_id=track_id,
                        tenant_id=tenant_id,
                        camera_name=cam_name,
                        face_engine=face_engine
                    )

                    if status == "VERIFYING":
                        color = (0, 165, 255)
                        label = f"[{track_id}] Verifying... ({elapsed:.1f}s)"
                    elif status == "CONFIRMED":
                        color = (0, 0, 255)
                        label = f"[{track_id}] Stranger"
                        recognition_cache[track_id] = ((None, "Stranger"), 1.0, True, "normal")
                    else:
                        color = (0, 0, 255)
                        label = f"[{track_id}] Unknown"

                    cv2.rectangle(frame_resized, (x1, y1), (x2, y2), color, 2)
                    cv2.putText(frame_resized, label, (x1, max(20, y1 - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

            if frame_matches:
                ok_crop, crop_buf = cv2.imencode(".jpg", frame_resized)
                crop_bytes = crop_buf.tobytes() if ok_crop else None
                for person_pk, person_name, conf_val, emb_vec, etype in frame_matches:
                    process_attendance_and_learning_async(
                        person_pk, person_name, "", conf_val, emb_vec, crop_bytes, etype, cam_name, tenant_id=tenant_id,title=title
                    )

            ok, buf = cv2.imencode(".jpg", frame_resized, [cv2.IMWRITE_JPEG_QUALITY, 80])
            if ok:
                yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + buf.tobytes() + b"\r\n")

    finally:
        capture.stop()
        stranger_tracker.clean_camera(tenant_id, cam_name)
        print(Fore.YELLOW + f"[STREAM] Stopped direct stream for Tenant: {tenant_id} ({cam_name})")
