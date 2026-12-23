import json
import time
from pathlib import Path
import cv2
import vision_core as vc


def _replace_with_retry(tmp_path: Path, target_path: Path, retries: int = 6, delay: float = 0.03) -> bool:
    for _ in range(retries):
        try:
            tmp_path.replace(target_path)
            return True
        except PermissionError:
            time.sleep(delay)
    return False


def main(cam_index=0, model_path="models/face_landmarker.task", out_dir="captures"):
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    json_file = out_path / "latest.json"
    tmp_json = out_path / "latest.tmp.json"
    img_file = out_path / "latest.jpg"
    tmp_img = out_path / "latest.tmp.jpg"

    lm = vc.create_landmarker(model_path)
    cap = cv2.VideoCapture(cam_index, cv2.CAP_DSHOW)
    if not cap.isOpened():
        raise RuntimeError("无法打开摄像头")
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    for _ in range(5):
        cap.read()

    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                time.sleep(0.05)
                continue

            try:
                res = vc.detect_face_and_eyes_from_bgr(frame, lm)
                payload = {"ts": time.time(), **res}

                # 1. 先写临时图再替换，避免 MATLAB 读到半截 JPG
                if cv2.imwrite(str(tmp_img), frame):
                    if not _replace_with_retry(tmp_img, img_file):
                        cv2.imwrite(str(img_file), frame)

                # 2. 先写临时 JSON 再替换；若仍被 Windows 占用则直接覆盖兜底
                text = json.dumps(payload)
                tmp_json.write_text(text, encoding="utf-8")
                if not _replace_with_retry(tmp_json, json_file):
                    json_file.write_text(text, encoding="utf-8")
            except Exception as e:
                print(f"[warn] 本帧跳过: {e}")

            time.sleep(0.15)
    finally:
        cap.release()


if __name__ == "__main__":
    main()