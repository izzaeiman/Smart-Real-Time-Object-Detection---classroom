import cv2
import numpy as np
import os
import time
from collections import deque
from ultralytics import YOLO
import config
import utils

# ==============================================================================
# SMART CLASSROOM -- REAL-TIME DETECTION ENGINE
# ==============================================================================
# Handles webcam, video files, and static images.
#
# PIPELINE (what to say in viva):
#   Input (webcam / file)
#     -> OpenCV grabs a frame
#       -> YOLOv8 runs inference on the frame
#         -> we filter to our 15 classroom classes
#           -> draw bounding boxes + HUD overlay
#             -> display in OpenCV window
#               -> repeat until user presses Q


def load_model():
    """
    Loads the pretrained YOLOv8 Nano model (yolov8n.pt).
    This model is trained on the full COCO dataset (80 classes, 330k+ images).
    We filter its output to our 15 classroom classes in the detection loop.

    Returns:
        model     (YOLO) : ready-to-use Ultralytics model
        is_custom (bool) : always False (we use pretrained COCO)
    """
    model_path = os.path.join(config.BASE_DIR, "yolov8n.pt")
    if not os.path.exists(model_path):
        model_path = "yolov8n.pt"   # triggers auto-download on first run

    print("[INFO] Loading pretrained yolov8n.pt (COCO 80-class)")

    # GPU if available, otherwise CPU
    try:
        import torch
        device = "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        device = "cpu"
    print(f"[INFO] Device: {device.upper()}")

    model = YOLO(model_path)
    model.to(device)

    print(f"[INFO] Model ready -- {len(model.names)} classes loaded")
    return model, False


# ── Shared HUD style dict (built once from config) ──────────────────────────

def _hud_style():
    return {
        'bg':     config.HUD_BG,
        'alpha':  config.HUD_ALPHA,
        'text':   config.HUD_TEXT,
        'accent': config.HUD_ACCENT,
        'scale':  config.FONT_SCALE,
        'thick':  config.FONT_THICK,
    }


# ==============================================================================
# MAIN DETECTION LOOP  --  webcam / video / image
# ==============================================================================

def run_detection(source=0):
    """
    Opens the source, runs YOLO inference frame-by-frame, and displays results.

    Args:
        source: 0 for webcam, or a file path (str) for video/image.

    Keyboard controls (inside the OpenCV window):
        Q  -- quit
        S  -- save screenshot
        +  -- raise confidence threshold
        -  -- lower confidence threshold
    """
    model, is_custom = load_model()
    colors = utils.generate_class_colors(config.CUSTOM_CLASSES)
    style  = _hud_style()

    # ── Determine source type ────────────────────────────────────────────────
    is_image = False
    if isinstance(source, str) and source.isdigit():
        source = int(source)

    if isinstance(source, str):
        ext = os.path.splitext(source)[1].lower()
        if ext in ('.jpg', '.jpeg', '.png', '.bmp', '.webp'):
            is_image = True

    # ── Open source ──────────────────────────────────────────────────────────
    cap = None
    static_frame = None

    if is_image:
        print(f"[INFO] Loading image: {source}")
        static_frame = cv2.imread(source)
        if static_frame is None:
            print(f"[ERROR] Cannot read image: {source}")
            return
    else:
        print(f"[INFO] Opening stream: {source}")
        cap = cv2.VideoCapture(source)
        if isinstance(source, int):
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        if not cap.isOpened():
            print(f"[ERROR] Cannot open source: {source}")
            return

    # ── State ────────────────────────────────────────────────────────────────
    ftimes  = deque(maxlen=30)          # rolling frame-time buffer for smooth FPS
    conf    = config.DEFAULT_CONF
    flash   = ""
    ftimer  = 0                         # frames remaining for flash banner

    win = "Smart Classroom AI Detection System"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win, 800, 600)

    mode = "IMAGE" if is_image else ("WEBCAM" if isinstance(source, int) else "VIDEO")
    print(f"\n{'='*60}")
    print(f"  DETECTION ACTIVE -- {mode} MODE")
    print(f"  Q=quit  S=screenshot  +=conf up  -=conf down")
    print(f"{'='*60}\n")

    # ── Loop ─────────────────────────────────────────────────────────────────
    while True:
        t0 = time.time()

        # grab frame
        if is_image:
            frame = static_frame.copy()
        else:
            ok, frame = cap.read()
            if not ok:
                # video ended -- show message and wait for Q
                end = np.zeros((480, 640, 3), dtype=np.uint8)
                cv2.putText(end, "VIDEO ENDED -- press Q to exit",
                            (50, 240), cv2.FONT_HERSHEY_SIMPLEX,
                            0.9, (0, 215, 255), 2, cv2.LINE_AA)
                cv2.imshow(win, end)
                while (cv2.waitKey(100) & 0xFF) not in (ord('q'), ord('Q')):
                    pass
                break

        # ── YOLO inference ───────────────────────────────────────────────────
        results = model(frame, conf=conf, verbose=False)[0]

        # ── Parse detections ─────────────────────────────────────────────────
        counts = {c: 0 for c in config.CUSTOM_CLASSES}

        if results.boxes is not None:
            for box in results.boxes:
                xyxy   = box.xyxy[0].tolist()
                score  = float(box.conf[0].item())
                cls_id = int(box.cls[0].item())

                # map class ID -> our classroom name
                if is_custom:
                    name = (config.CUSTOM_CLASSES[cls_id]
                            if 0 <= cls_id < len(config.CUSTOM_CLASSES)
                            else None)
                else:
                    name = config.COCO_CLASSES_MAP.get(cls_id)

                if name is None:
                    continue        # not a classroom object -- skip

                counts[name] += 1
                utils.draw_corner_box(frame, xyxy, colors[name],
                                      name.capitalize(), score)

        # ── FPS (rolling average) ────────────────────────────────────────────
        ftimes.append(time.time() - t0)
        fps = (1.0 / np.mean(ftimes)) if ftimes else 0.0
        if is_image:
            fps = 0.0

        # ── Overlays ─────────────────────────────────────────────────────────
        utils.draw_hud(frame, fps, conf, counts, style)
        utils.draw_footer(frame, style)

        if ftimer > 0:
            utils.draw_flash(frame, flash, ftimer)
            ftimer -= 1

        cv2.imshow(win, frame)

        # ── Key handling ─────────────────────────────────────────────────────
        wait = 30 if is_image else 1
        key  = cv2.waitKey(wait) & 0xFF

        if key in (ord('q'), ord('Q')):
            print("[INFO] Quit.")
            break

        elif key in (ord('s'), ord('S')):
            ts   = time.strftime("%Y%m%d_%H%M%S")
            path = os.path.join(config.SCREENSHOTS_DIR, f"{ts}.jpg")
            cv2.imwrite(path, frame)
            flash  = f"SCREENSHOT SAVED: {ts}.jpg"
            ftimer = 45
            print(f"[INFO] Screenshot -> {path}")

        elif key in (ord('+'), ord('=')):
            conf = min(conf + config.CONF_STEP, config.MAX_CONF)
            print(f"[INFO] Conf -> {conf:.0%}")

        elif key in (ord('-'), ord('_')):
            conf = max(conf - config.CONF_STEP, config.MIN_CONF)
            print(f"[INFO] Conf -> {conf:.0%}")

    # ── Cleanup ──────────────────────────────────────────────────────────────
    if cap:
        cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    run_detection(0)
