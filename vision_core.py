from pathlib import Path
import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision

LEFT_EYE_IDX = [33, 133, 159, 145]   # 左外角、左内角、上眼睑、下眼睑
RIGHT_EYE_IDX = [362, 263, 386, 374] # 右内角、右外角、上眼睑、下眼睑


def create_landmarker(model_path: str, max_faces: int = 5):
    base_options = mp_python.BaseOptions(model_asset_path=str(Path(model_path)))
    options = mp_vision.FaceLandmarkerOptions(
        base_options=base_options,
        running_mode=mp_vision.RunningMode.IMAGE,
        num_faces=max_faces,
    )
    return mp_vision.FaceLandmarker.create_from_options(options)


def detect_face_and_eyes_from_bgr(bgr_img, landmarker):
    h, w, _ = bgr_img.shape
    rgb_img = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_img)
    result = landmarker.detect(mp_image)

    if not result.face_landmarks:
        return {
            "found": False,
            "count": 0,
            "faces": [],
            "bbox": [],
            "left_eye": [],
            "right_eye": [],
        }

    faces = []
    for lms in result.face_landmarks:
        xs = [lm.x * w for lm in lms]
        ys = [lm.y * h for lm in lms]
        x0, y0, x1, y1 = min(xs), min(ys), max(xs), max(ys)

        def eye_center(indices):
            cx = sum(lms[i].x * w for i in indices) / len(indices)
            cy = sum(lms[i].y * h for i in indices) / len(indices)
            return [float(cx), float(cy)]

        faces.append({
            "bbox": [float(x0), float(y0), float(max(0.0, x1 - x0)), float(max(0.0, y1 - y0))],
            "left_eye": eye_center(LEFT_EYE_IDX),
            "right_eye": eye_center(RIGHT_EYE_IDX),
        })

    # 按人脸框面积从大到小排序（离镜头最近的人排在第一个）
    faces.sort(key=lambda f: f["bbox"][2] * f["bbox"][3], reverse=True)
    primary = faces[0]

    return {
        "found": True,
        "count": len(faces),
        "faces": faces,
        "bbox": primary["bbox"],
        "left_eye": primary["left_eye"],
        "right_eye": primary["right_eye"],
    }


def capture_once(cam_index: int = 0, save_path: str = ""):
    cap = cv2.VideoCapture(cam_index)
    if not cap.isOpened():
        return None
    try:
        ok, frame = cap.read()
        if not ok or frame is None:
            return None
        if save_path:
            out = Path(save_path)
            out.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(out), frame)
        return frame
    finally:
        cap.release()