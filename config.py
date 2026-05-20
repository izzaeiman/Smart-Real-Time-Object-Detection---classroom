import os

# ==============================================================================
# SMART CLASSROOM OBJECT DETECTION -- CONFIGURATION
# ==============================================================================
# Centralizes all settings so every other file imports from here.
# This is a key software-engineering pattern: separation of concerns.

# ── Directory Paths ──────────────────────────────────────────────────────────
BASE_DIR        = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR      = os.path.join(BASE_DIR, "models")
SCREENSHOTS_DIR = os.path.join(BASE_DIR, "screenshots")
OUTPUTS_DIR     = os.path.join(BASE_DIR, "outputs")
DATASETS_DIR    = os.path.join(BASE_DIR, "datasets")
REPORTS_DIR     = os.path.join(BASE_DIR, "reports")

# Create folders if they don't exist
for _d in [MODELS_DIR, SCREENSHOTS_DIR, OUTPUTS_DIR, DATASETS_DIR, REPORTS_DIR]:
    os.makedirs(_d, exist_ok=True)

# ── COCO Class Filter ───────────────────────────────────────────────────────
# YOLOv8 pretrained on COCO has 80 classes. We only care about 15 classroom
# objects. This dict maps COCO class-ID -> display name.
# NOTE: COCO has no "pen" class. Class 79 is "toothbrush" which looks similar
#       (long, thin, handheld) so we remap it to "pen".
COCO_CLASSES_MAP = {
    0:  "person",
    24: "backpack",
    26: "handbag",
    39: "bottle",
    41: "cup",
    56: "chair",
    62: "tv",
    63: "laptop",
    64: "mouse",
    66: "keyboard",
    67: "cell phone",
    73: "book",
    74: "clock",
    76: "scissors",
    79: "pen",          # remapped from "toothbrush"
}

# Ordered list of our 15 target classes (used for colors, counts, training)
CUSTOM_CLASSES = list(COCO_CLASSES_MAP.values())

# ── Detection Defaults ───────────────────────────────────────────────────────
DEFAULT_CONF = 0.25     # starting confidence threshold (good for varied lighting)
MIN_CONF     = 0.10
MAX_CONF     = 0.95
CONF_STEP    = 0.05     # how much +/- keys change threshold

# ── HUD Visual Style (BGR colours for OpenCV) ────────────────────────────────
HUD_BG       = (20, 20, 20)       # dark overlay background
HUD_ALPHA    = 0.75               # overlay transparency
HUD_TEXT     = (255, 255, 255)    # white text
HUD_ACCENT   = (0, 215, 255)     # gold/cyan accent
FONT_SCALE   = 0.55
FONT_THICK   = 1
