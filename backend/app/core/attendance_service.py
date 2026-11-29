import os
import time
import uuid
import pickle
import base64
import threading
from datetime import datetime
import pytz
import cv2
import numpy as np
from colorama import Fore, Style

from app.database.tenant_manager import get_tenant_session
from app.model.models import Person, PersonFace

FILE = "ATTENDANCE_SERVICE.py"
IST = pytz.timezone("Asia/Kolkata")

_last_seen = {}
_last_seen_lock = threading.Lock()
_detection_counters = {}

def process_attendance_and_learning_async(
    person_pk, 
    person_name, 
    emp_no, 
    conf, 
    raw_emb, 
    full_frame_bytes, 
    embed_type="normal", 
    camera_name="CCTV",
    tenant_id="vision",
    title="IN"
):
    """Runs asynchronously in background thread to avoid blocking video stream."""
    thread = threading.Thread(
        target=_execute_task,
        args=(person_pk, person_name, emp_no, conf, raw_emb, full_frame_bytes, embed_type, camera_name, tenant_id,title),
        daemon=True
    )
    thread.start()

def _execute_task(person_pk, person_name, emp_no, conf, raw_emb, full_frame_bytes, embed_type, camera_name, tenant_id, title):
    try:
        cooldown_sec = float(os.getenv("ATTENDANCE_COOLDOWN_MINUTES", 1.0)) * 60.0
        now_ts = time.time()
        cooldown_key = (tenant_id, camera_name, person_pk)

        # 1. Cooldown Check per Tenant, Camera & Person
        with _last_seen_lock:
            last_ts = _last_seen.get(cooldown_key, 0)
            if now_ts - last_ts < cooldown_sec:
                remaining = int(cooldown_sec - (now_ts - last_ts))
                print(Fore.YELLOW + f"[{FILE}][{tenant_id}] [COOLDOWN ACTIVE] {person_name} ({emp_no}) punched {int(now_ts - last_ts)}s ago. Next punch allowed in {remaining}s. Skipping duplicate.")
                return
            _last_seen[cooldown_key] = now_ts

        now = datetime.now(IST)
        today_date_str = str(now.date())
        time_str = now.strftime("%H:%M:%S")
        date_str = now.strftime("%a, %d %b %Y")

        # 2. Dynamic Filename Construction
        label_slug = (person_name or "unknown").lower().replace(" ", "_")
        counter_key = f"{tenant_id}_{label_slug}_{today_date_str}"
        _detection_counters[counter_key] = _detection_counters.get(counter_key, 0) + 1
        counter = _detection_counters[counter_key]
        custom_filename = f"{label_slug}-{now.strftime('%Y%m%d-%H%M%S')}-{counter}.jpeg"

        # 3. Burn OSD Bar into Frame Image in RAM (Reference Style)
        formatted_image_b64 = None
        if full_frame_bytes:
            nparr = np.frombuffer(full_frame_bytes, np.uint8)
            img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            if img is not None:
                h, w, _ = img.shape

                # Reference Format: "Wed, 19 Nov 2026  11:48:23  |  Camera: Gate-1"
                date_str = now.strftime("%a, %d %b %Y")
                time_str = now.strftime("%H:%M:%S")
                overlay_text = f"{date_str}  {time_str}  |  Camera: {camera_name}"

                # Dynamic Font Calculation
                font = cv2.FONT_HERSHEY_SIMPLEX
                font_scale = max(0.5, h / 720.0) * 0.7
                font_thickness = max(1, int(font_scale * 1.5))

                (text_w, text_h), baseline = cv2.getTextSize(overlay_text, font, font_scale, font_thickness)
                bar_height = max(40, text_h + baseline + 20)

                # Black Bar Background at Bottom
                cv2.rectangle(img, (0, h - bar_height), (w, h), (0, 0, 0), -1)

                text_x = 20
                text_y = h - baseline - 10

                # Dual-layer OSD Text: Shadow (Black) + Foreground (Crisp White)
                cv2.putText(img, overlay_text, (text_x, text_y), font, font_scale, (0, 0, 0), font_thickness + 2, cv2.LINE_AA)
                cv2.putText(img, overlay_text, (text_x, text_y), font, font_scale, (255, 255, 255), font_thickness, cv2.LINE_AA)

                success, encoded = cv2.imencode(".jpg", img)
                if success:
                    raw_b64 = base64.b64encode(encoded.tobytes()).decode("utf-8")
                    formatted_image_b64 = f"data:image/jpeg;base64,{raw_b64}"

        # 4. Connect to Tenant's Database for Person UUID, Auto-Learning & Direct Insert
        db = get_tenant_session(tenant_id)
        person_uuid = str(person_pk)
        try:
            person_obj = db.query(Person).filter((Person.unique_id == person_pk) | (Person.id == str(person_pk))).first()
            if person_obj:
                person_uuid = person_obj.id
                if not emp_no and person_obj.register_number:
                    emp_no = person_obj.register_number

            # Auto-Learning in Tenant's Database (if conf >= AUTO_LEARN_THRESHOLD)
            auto_learn_thresh = float(os.getenv("AUTO_LEARN_THRESHOLD", 0.58))
            if conf >= auto_learn_thresh and person_obj and raw_emb is not None:
                norm_emb = raw_emb / (np.linalg.norm(raw_emb) + 1e-6)
                attr_name = "face_embedding_mask" if embed_type == "mask" else "face_embedding"
                existing_bytes = getattr(person_obj, attr_name)

                current_list = []
                if existing_bytes:
                    try:
                        loaded = pickle.loads(existing_bytes)
                        current_list = loaded if isinstance(loaded, list) else [loaded]
                    except Exception:
                        current_list = []

                if not any(np.dot(norm_emb, e) > 0.95 for e in current_list):
                    current_list.append(norm_emb)
                    if len(current_list) > 5:
                        current_list = current_list[-5:]
                    setattr(person_obj, attr_name, pickle.dumps(current_list))
                    db.commit()
                    print(Fore.MAGENTA + f"[{FILE}][{tenant_id}] [AUTO-LEARN] Added new angle vector for {person_name} ({embed_type}, total: {len(current_list)})")

            # 5. Direct Insert Attendance Record into Tenant's person_face Table
            new_attendance = PersonFace(
                id=str(uuid.uuid4()),
                status=True,
                created_by_id="SYSTEM",
                created_on=now.replace(tzinfo=None),
                updated_by_id=None,
                updated_on=None,
                person_id=str(person_uuid),
                camera_id=camera_name,
                camera_unique_id=None,
                person_no=emp_no,
                image=formatted_image_b64,
                date=now.date(),
                title=str(title).strip().upper() if title else "IN"
            )
            db.add(new_attendance)
            db.commit()
            print(Fore.GREEN + Style.BRIGHT + f"[{FILE}][{tenant_id}] [DB INSERT OK] Person: {person_name} ({emp_no}) | Cam: {camera_name} | Date: {today_date_str} saved to person_face!")

        except Exception as db_err:
            db.rollback()
            print(Fore.RED + f"[{FILE}][{tenant_id}] [DB ERROR] Attendance insert failed: {db_err}")
        finally:
            db.close()

    except Exception as e:
        print(Fore.RED + f"[{FILE}] [ERROR] Attendance task failed: {e}")
