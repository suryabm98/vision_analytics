import os
import cv2
import base64
import numpy as np
from typing import Optional, List, Dict, Any
from pydantic import BaseModel
from fastapi import APIRouter, File, UploadFile, Form, HTTPException, Query, Request
from fastapi.responses import StreamingResponse
from colorama import Fore, Style

from app.core.face_engine import parse_rgb_code

from app.database.tenant_manager import (
    get_tenant_database_name, 
    get_tenant_session,
    verify_tenant_access_token
)
from app.model.models import Person,PersonType,DeviceConnected
from datetime import datetime, date
import uuid


from app.core.face_engine import face_engine
from app.core.tracker import LightweightFaceTracker, letterbox_resize
from app.core.stranger import stranger_tracker
from app.core.attendance_service import process_attendance_and_learning_async
from app.core.streamer import generate_video_stream

router = APIRouter(prefix="/api/v1", tags=["Vision Stream Router"])

FILE = "STREAM_ROUTER.py"

# Secret Access Token for Blob API
VALID_ACCESS_TOKEN = os.getenv("API_ACCESS_TOKEN", "vision_secret_token_123")

# Tracker instance per tenant/camera for Blob processing
blob_trackers: Dict[str, LightweightFaceTracker] = {}
recognition_cache: Dict[str, Dict[str, Any]] = {}


# ==============================================================================
# 1. CORE REQUIREMENT: BLOB AI STREAM PROCESSOR (For Tkinter VMS Edge Client)
# ==============================================================================
@router.post("/stream/deduction")
async def process_frame_blob(
    tenant_id: str = Form(..., description="Tenant UUID"),
    access_token: str = Form(..., description="Secret Security Access Token"),
    camera_name: Optional[str] = Form("CCTV", description="Camera Name / Label"),
    title: Optional[str] = Form("IN", description="Punch type: IN or OUT"),
    file: UploadFile = File(..., description="Camera Frame Image Blob (JPEG)")
):
    """
    Receives Video Frame Blob from Tkinter VMS -> Runs GPU Face Recognition -> Returns JSON Coordinates & Identity.
    1. Validates access_token and tenant_id.
    2. Runs face recognition against tenant embeddings.
    3. Stranger auto-enrollment in DB person table.
    4. Returns ultra-lightweight JSON detections.
    """
    tenant_uuid = tenant_id.strip()

    # 1. Tenant & Access Token Validation (Database Multi-Tenant Security)
    db_name = verify_tenant_access_token(tenant_uuid, access_token)
    if not db_name:
        # Fallback check for transitional compatibility
        fallback_token = os.getenv("API_ACCESS_TOKEN", "vision_secret_token_123")
        if access_token.strip() == fallback_token:
            db_name = get_tenant_database_name(tenant_uuid)

        if not db_name:
            raise HTTPException(
                status_code=401, 
                detail=f"Unauthorized: Invalid access_token for Tenant '{tenant_uuid}'!"
            )

    # 3. Read Binary Blob into OpenCV Image
    try:
        blob_bytes = await file.read()
        nparr = np.frombuffer(blob_bytes, np.uint8)
        frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if frame is None:
            raise ValueError("Corrupted image blob")
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Failed to decode frame blob: {e}")

    h_orig, w_orig = frame.shape[:2]
    frame_resized = letterbox_resize(frame, 1280, 960)

    # 4. InsightFace AI Detection on GPU
    try:
        faces = face_engine.app.get(frame_resized)
    except Exception:
        faces = []

    tracker_key = f"{tenant_uuid}_{camera_name}"
    if tracker_key not in blob_trackers:
        blob_trackers[tracker_key] = LightweightFaceTracker(max_disappeared=5, iou_threshold=0.3)
        recognition_cache[tracker_key] = {}

    tracker = blob_trackers[tracker_key]
    rec_cache = recognition_cache[tracker_key]

    detected_boxes = []
    valid_faces = []

    # Filter faces by size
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
    face_output_list = []

    # Coordinate scaling back to original frame size (accounting for letterbox padding)
    letterbox_scale = min(1280.0 / w_orig, 960.0 / h_orig)
    new_w = int(w_orig * letterbox_scale)
    new_h = int(h_orig * letterbox_scale)
    x_off = (1280 - new_w) // 2
    y_off = (960 - new_h) // 2

    for idx, face in enumerate(valid_faces):
        bbox = face.bbox.astype(float)
        x1 = max(0, min(w_orig, int((bbox[0] - x_off) / letterbox_scale)))
        y1 = max(0, min(h_orig, int((bbox[1] - y_off) / letterbox_scale)))
        x2 = max(0, min(w_orig, int((bbox[2] - x_off) / letterbox_scale)))
        y2 = max(0, min(h_orig, int((bbox[3] - y_off) / letterbox_scale)))

        track_id = tracked_results.get(idx, "ID-?")

        # 5. Check Cache or Compute Face Embeddings
        # Cached format: (match, conf, confident, embed_type, punch_done)
        cached = rec_cache.get(track_id)
        # Re-compute if not cached OR if previous detection was LOW_CONF (so it can upgrade to confident)
        if cached and cached[0] is not None and cached[2] is True:
            match = cached[0]
            conf = cached[1]
            confident = cached[2]
            embed_type = cached[3]
            punch_done = cached[4] if len(cached) > 4 else False
            emb = face.embedding
        else:
            emb = face.embedding
            norm = np.linalg.norm(emb)
            if norm <= 0:
                continue
            emb = emb / norm
            match, conf, confident, embed_type = face_engine.recognize_face(emb, tenant_id=tenant_uuid)
            punch_done = False
            if match is not None:
                rec_cache[track_id] = (match, conf, confident, embed_type, punch_done)
            else:
                match, conf, confident, embed_type = None, conf, False, None

        # 6. Known Person vs Stranger Workflow
        if match:
            person_pk, person_name = match[0], match[1]
            status_type = "KNOWN" if confident else "LOW_CONF"

            # Dynamic Person Type Color from RAM Cache
            color_info = face_engine.get_person_color(tenant_uuid, person_pk)
            box_bgr = color_info["bgr"]
            box_rgb = color_info["rgb"]
            type_name = color_info.get("name", "Unknown")

            # Async Attendance Trigger
            if confident:
                if not punch_done:
                    # Mark punch_done for this track so attendance triggers once per track encounter
                    rec_cache[track_id] = (match, conf, confident, embed_type, True)

                    # -----------------------------------------------------------------
                    # ✅ Draw Bounding Box & Name Tag in Person Type Color (Above Head)
                    # -----------------------------------------------------------------
                    annotated_frame = frame.copy()

                    # 1. Face Bounding Box in Person Type Color
                    cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), box_bgr, 2)

                    # 2. Name & Confidence Percentage Text placed ABOVE THE HEAD
                    conf_pct = float(conf) * 100.0
                    label_text = f"{person_name} {conf_pct:.1f}%"

                    # Calculate offset above forehead to sit above hair/head
                    box_h = y2 - y1
                    head_offset = max(18, int(box_h * 0.25))
                    text_y = max(30, y1 - head_offset)

                    cv2.putText(
                        annotated_frame, 
                        label_text, 
                        (x1, text_y), 
                        cv2.FONT_HERSHEY_SIMPLEX, 
                        0.65, 
                        box_bgr, 
                        2, 
                        cv2.LINE_AA
                    )

                    # Encode annotated frame with Box & Text
                    ok_crop, crop_buf = cv2.imencode(".jpg", annotated_frame)
                    crop_bytes = crop_buf.tobytes() if ok_crop else None

                    # print(Fore.CYAN + f"[{FILE}][{tenant_uuid}] Triggering attendance for {person_name} (conf: {conf_pct:.1f}%)...")
                    print(Fore.CYAN + f"[{FILE}][{tenant_uuid}] Triggering attendance for {person_name} | Camera: {camera_name} | Title: {title}")
                    process_attendance_and_learning_async(
                        person_pk, person_name, "", float(conf), emb, crop_bytes, embed_type, camera_name, tenant_id=tenant_uuid,title=title)
            else:
                print(Fore.YELLOW + f"[{FILE}][{tenant_uuid}] [LOW_CONF] Person: {person_name} matched ({float(conf)*100:.1f}%), but margin check failed. Attendance not triggered.")

            face_output_list.append({
                "track_id": track_id,
                "name": person_name,
                "confidence": round(float(conf) * 100, 1),
                "type": status_type,
                "box": [x1, y1, x2, y2],
                "rgb": box_rgb,
                "person_type": type_name
            })

        else:
            # Crop face above the neck for lightweight storage (approx 8-12 KB)
            h_f, w_f = y2 - y1, x2 - x1
            pad_y_top = int(h_f * 0.20)  # forehead & hair
            pad_y_bot = int(h_f * 0.10)  # chin / above neck
            pad_x = int(w_f * 0.15)      # cheeks margin
            cy1 = max(0, y1 - pad_y_top)
            cy2 = min(h_orig, y2 + pad_y_bot)
            cx1 = max(0, x1 - pad_x)
            cx2 = min(w_orig, x2 + pad_x)

            face_crop_b64 = None
            if cy2 > cy1 and cx2 > cx1:
                crop = frame[cy1:cy2, cx1:cx2]
                if crop.size > 0:
                    crop_small = cv2.resize(crop, (200, 200), interpolation=cv2.INTER_AREA)
                    ok_enc, buf = cv2.imencode(".jpg", crop_small, [cv2.IMWRITE_JPEG_QUALITY, 85])
                    if ok_enc:
                        face_crop_b64 = "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("utf-8")

            # Lead Workflow (1.5s Hold & Auto DB Enrollment into Person table)
            status, elapsed = stranger_tracker.process_unknown_face(
                face=face,
                emb=emb,
                track_id=track_id,
                tenant_id=tenant_uuid,
                camera_name=camera_name,
                face_engine=face_engine,
                face_crop_b64=face_crop_b64
            )

            # Resolve colors for Unknown and Lead candidates
            lead_info = face_engine.get_type_color_by_name(tenant_uuid, "Lead")
            lead_rgb = lead_info["rgb"]
            unknown_info = face_engine.get_person_color(tenant_uuid, None)
            unknown_rgb = unknown_info["rgb"]

            if status == "CONFIRMED":
                rec_cache[track_id] = ((None, "Lead"), 1.0, True, "normal", False)
                face_output_list.append({
                    "track_id": track_id,
                    "name": "Lead",
                    "confidence": 100.0,
                    "type": "LEAD",
                    "box": [x1, y1, x2, y2],
                    "rgb": lead_rgb,
                    "person_type": "Lead"
                })
            elif status == "VERIFYING":
                face_output_list.append({
                    "track_id": track_id,
                    "name": f"Verifying ({elapsed:.1f}s)",
                    "confidence": 0.0,
                    "type": "VERIFYING",
                    "box": [x1, y1, x2, y2],
                    "rgb": [235, 116, 52],  # Lead / Verifying Orange
                    "person_type": "Verifying"
                })
            else:
                face_output_list.append({
                    "track_id": track_id,
                    "name": "Unknown",
                    "confidence": 0.0,
                    "type": "UNKNOWN",
                    "box": [x1, y1, x2, y2],
                    "rgb": unknown_rgb,
                    "person_type": "Unknown"
                })

    # 7. Ultra-Light JSON Response back to Tkinter (< 1 KB)
    return {
        "status": "success",
        "tenant_id": tenant_uuid,
        "camera_name": camera_name,
        "faces_count": len(face_output_list),
        "faces": face_output_list
    }


# ==============================================================================
# 2. TENANT VERIFY (Zero Camera Table Lookups)
# ==============================================================================
class TenantVerifyRequest(BaseModel):
    tenant_id: str

@router.post("/tenant/verify")

async def verify_tenant(payload: TenantVerifyRequest):
    """Verifies Tenant UUID against Common DB and returns registered persons count (Zero camera table queries)."""
    tenant_uuid = payload.tenant_id.strip()
    db_name = get_tenant_database_name(tenant_uuid)
    if not db_name:
        raise HTTPException(
            status_code=404, 
            detail=f"Tenant ID '{tenant_uuid}' not found in Common DB 'tenant' table."
        )

    try:
        db = get_tenant_session(tenant_uuid)
        person_count = db.query(Person).filter(Person.face_embedding.isnot(None)).count()
        db.close()
    except Exception as e:
        raise HTTPException(
            status_code=500, 
            detail=f"Database connection failed for Tenant '{tenant_uuid}' (DB: '{db_name}'): {e}"
        )

    return {
        "status": "success",
        "tenant_id": tenant_uuid,
        "database_name": db_name,
        "tenant_name": db_name.replace("_", " ").title(),
        "registered_persons": person_count
    }


# ==============================================================================
# 3. DIRECT STREAM VIDEO FEED (Zero Camera Table Lookups)
# ==============================================================================
@router.get("/stream/video-feed")
async def live_video_feed(
    tenant_id: str = Query(..., description="Unique Tenant UUID from Common DB"),
    stream_url: str = Query(..., description="Direct Camera RTSP URL is strictly required"),
    camera_name: Optional[str] = Query("CCTV", description="Optional Camera Name"),
    title: Optional[str] = Query("IN", description="Optional Punch title: IN or OUT")
):
    """Directly streams video from the provided stream_url without querying any camera table."""
    tenant_uuid = tenant_id.strip()
    clean_stream_url = stream_url.strip()

    if not clean_stream_url:
        raise HTTPException(status_code=400, detail="stream_url is required.")

    db_name = get_tenant_database_name(tenant_uuid)
    if not db_name:
        raise HTTPException(
            status_code=404, 
            detail=f"Tenant ID '{tenant_uuid}' not found in Common DB."
        )

    return StreamingResponse(
        generate_video_stream(
            tenant_id=tenant_uuid, 
            stream_url=clean_stream_url,
            camera_name=camera_name or "CCTV",
            title=title or "IN"
        ),
        media_type="multipart/x-mixed-replace; boundary=frame"
    )

'''=====================================person types & colors====================================='''

@router.get("/person-types", tags=["Person Types & Colors"])

@router.get("/person-types/colors-deduction", tags=["Person Types & Colors"])
async def get_person_types(
    tenant_id: str = Query(..., description="Tenant UUID"),
    access_token: Optional[str] = Query(None, description="Tenant secret token")
):
    """
    Returns all person_type categories with their parsed RGB, BGR, and Hex color codes
    for the given Tenant.
    """
    # 1. Optional Token Security Validation
    if access_token and not verify_tenant_access_token(tenant_id, access_token):
        raise HTTPException(status_code=401, detail="Unauthorized: Invalid access_token!")

    # 2. Connect to Tenant DB
    try:
        db = get_tenant_session(tenant_id)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Database connection error: {e}")

    try:
        # 3. Query all active person types
        types = db.query(PersonType).filter(PersonType.status == True).all()
        result = []
        for pt in types:
            rgb, bgr = parse_rgb_code(pt.rgb_code)
            result.append({
                "id": str(pt.id),
                "name": pt.name,
                "rgb_code": pt.rgb_code,
                "rgb": rgb,
                "bgr": list(bgr),
                "hex_code": pt.hex_code
            })

        return {
            "status": "success",
            "tenant_id": tenant_id,
            "count": len(result),
            "person_types": result
        }
    finally:
        db.close()



# ==============================================================================
# DEVICE CONNECTED - DIRECT INSERT API (Matching Exact Client JSON)
# ==============================================================================

class DeviceItem(BaseModel):
    device_id: Optional[int] = 0
    created_date: Optional[str] = None  # "2026-11-26 15:16:07"
    camera_name: Optional[str] = None   # "main_gate"
    ip_address: Optional[str] = None    # "192.168.1.60"
    status: Optional[str] = "Online"    # "Online" / "Offline"


class DevicePayload(BaseModel):
    tenant_id: str                      # "c78b4e21-5a21-4d3b-9a28-98e6e5a4f321"
    devices: List[DeviceItem]


def _parse_datetime(dt_str: Optional[str]):
    """Helper function to parse date string into (date_obj, datetime_obj)."""
    if not dt_str:
        now = datetime.utcnow()
        return now.date(), now
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d", "%d-%m-%Y %H:%M:%S", "%d-%m-%Y"):
        try:
            dt = datetime.strptime(dt_str.strip(), fmt)
            return dt.date(), dt
        except Exception:
            pass
    now = datetime.utcnow()
    return now.date(), now


@router.post("/devices/insert", tags=["Device Connection"])
async def insert_device_connected(payload: DevicePayload):
    """
    Receives JSON device list with tenant_id:
      - If camera exists -> Updates connecting_status (Online/Offline) and updated_on.
      - If camera is new -> Inserts a new record.
    """
    target_tenant = payload.tenant_id.strip()
    if not target_tenant:
        raise HTTPException(status_code=400, detail="tenant_id is required in JSON payload.")

    # 1. Connect to Tenant Database
    try:
        db = get_tenant_session(target_tenant)
    except Exception as e:
        raise HTTPException(
            status_code=500, 
            detail=f"Database connection error for Tenant '{target_tenant}': {e}"
        )

    inserted_count = 0
    updated_count = 0

    try:
        for item in payload.devices:
            cam_name = item.camera_name.strip() if item.camera_name else None
            cam_ip = item.ip_address.strip() if item.ip_address else None
            conn_status = (item.status or "Online").strip()
            rec_date, rec_dt = _parse_datetime(item.created_date)

            if not cam_name and not cam_ip:
                continue

            # 2. Check if this camera already exists in DB (by camera_name first)
            existing = None
            if cam_name:
                existing = db.query(DeviceConnected).filter(DeviceConnected.camera_name == cam_name).first()
            elif cam_ip:
                existing = db.query(DeviceConnected).filter(DeviceConnected.camera_ip == cam_ip).first()

            if existing:
                # 👉 Direct Update by Unique UUID (Zero StaleDataError guarantee!)
                db.query(DeviceConnected).filter(DeviceConnected.id == existing.id).update({
                    DeviceConnected.connecting_status: conn_status,
                    DeviceConnected.camera_ip: cam_ip,
                    DeviceConnected.camera_name: cam_name,
                    DeviceConnected.date: rec_date,
                    DeviceConnected.updated_on: rec_dt,
                    DeviceConnected.updated_by_id: "SYSTEM"
                }, synchronize_session=False)
                updated_count += 1
            else:
                # 👉 New Camera Insert
                new_device = DeviceConnected(
                    id=str(uuid.uuid4()),
                    status=True,
                    created_by_id="SYSTEM",
                    created_on=rec_dt,
                    updated_by_id=None,
                    updated_on=None,
                    date=rec_date,
                    camera_name=cam_name,
                    camera_ip=cam_ip,
                    connecting_status=conn_status
                )
                db.add(new_device)
                inserted_count += 1    
                

        # 3. Commit changes to Database
        db.commit()
        print(Fore.GREEN + f"[{FILE}][{target_tenant}] Device Status Synced: {updated_count} updated, {inserted_count} inserted.")

        return {
            "status": "success",
            "tenant_id": target_tenant,
            "message": f"Successfully processed {len(payload.devices)} devices ({updated_count} updated, {inserted_count} inserted).",
            "inserted": inserted_count,
            "updated": updated_count,
            "total": len(payload.devices)
        }

    except Exception as e:
        db.rollback()
        raise HTTPException(status_code=500, detail=f"Database sync error: {e}")
    finally:
        db.close()



# ==============================================================================
# DEVICE CONNECTED - DELETE API
# ==============================================================================

class DeviceDeletePayload(BaseModel):
    tenant_id: str                      # "T001"
    device_id: Optional[int] = None     # 1
    camera_name: Optional[str] = None   # "Gate Cam"
    ip_address: Optional[str] = None    # "192.168.1.10"


@router.post("/devices/delete", tags=["Device Connection"])
@router.delete("/devices/delete", tags=["Device Connection"])
async def delete_device_connected(payload: DeviceDeletePayload):
    """
    Deletes a camera/device record from the device_connected table.
    Matches primarily by camera_name and ip_address.
    """
    target_tenant = payload.tenant_id.strip()
    if not target_tenant:
        raise HTTPException(status_code=400, detail="tenant_id is required in delete payload.")

    # 1. Connect to Tenant DB
    try:
        db = get_tenant_session(target_tenant)
    except Exception as e:
        raise HTTPException(
            status_code=500, 
            detail=f"Database connection error for Tenant '{target_tenant}': {e}"
        )

    try:
        cam_name = payload.camera_name.strip() if payload.camera_name else None
        cam_ip = payload.ip_address.strip() if payload.ip_address else None

        if not cam_name and not cam_ip:
            raise HTTPException(
                status_code=400, 
                detail="At least camera_name or ip_address is required to delete."
            )

        # 2. Search record to delete (Matches camera_name and ip_address)
        query = db.query(DeviceConnected)
        if cam_name and cam_ip:
            devices_to_delete = query.filter(
                (DeviceConnected.camera_name == cam_name) & (DeviceConnected.camera_ip == cam_ip)
            ).all()
        elif cam_name:
            devices_to_delete = query.filter(DeviceConnected.camera_name == cam_name).all()
        else:
            devices_to_delete = query.filter(DeviceConnected.camera_ip == cam_ip).all()

        # Fallback if both together not found, check by camera_name
        if not devices_to_delete and cam_name:
            devices_to_delete = db.query(DeviceConnected).filter(DeviceConnected.camera_name == cam_name).all()

        if not devices_to_delete:
            return {
                "status": "not_found",
                "tenant_id": target_tenant,
                "message": f"No device found matching: camera_name='{cam_name}', ip='{cam_ip}'",
                "deleted_count": 0
            }

        # 3. Delete records
        deleted_count = 0
        for dev in devices_to_delete:
            db.delete(dev)
            deleted_count += 1

        db.commit()
        print(Fore.YELLOW + f"[{FILE}][{target_tenant}] Deleted {deleted_count} device(s) matching '{cam_name}' ({cam_ip}) from device_connected table.")

        return {
            "status": "success",
            "tenant_id": target_tenant,
            "message": f"Successfully deleted {deleted_count} device(s).",
            "deleted_count": deleted_count
        }

    except HTTPException:
        raise
    except Exception as e:
        db.rollback()
        raise HTTPException(status_code=500, detail=f"Database delete error: {e}")
    finally:
        db.close()