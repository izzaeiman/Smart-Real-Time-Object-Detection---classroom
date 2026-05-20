import cv2
import numpy as np

# ==============================================================================
# SMART CLASSROOM -- DRAWING & VISUAL UTILITIES
# ==============================================================================
# All rendering logic lives here: bounding boxes, HUD overlay, footer bar,
# flash messages, and colour generation. Keeping this separate from detect.py
# makes both files short and easy to explain in viva.

# ── 15 Vibrant BGR Colours (one per class) ───────────────────────────────────
_PALETTE = [
    (255, 230, 0),    # cyan
    (80,  80,  255),  # coral red
    (80,  220, 80),   # emerald
    (0,   180, 255),  # amber
    (255, 120, 0),    # electric blue
    (240, 50,  200),  # purple
    (200, 0,   250),  # magenta
    (180, 250, 100),  # mint
    (150, 200, 0),    # teal
    (180, 100, 255),  # hot pink
    (0,   100, 255),  # deep orange
    (255, 200, 100),  # sky blue
    (0,   255, 255),  # yellow
    (250, 200, 200),  # lavender
    (50,  250, 50),   # neon green
]


def generate_class_colors(classes):
    """
    Maps each class name to a unique vibrant BGR colour.

    Args:
        classes (list): List of class name strings.
    Returns:
        dict: { class_name: (B, G, R) }
    """
    return {name: _PALETTE[i % len(_PALETTE)] for i, name in enumerate(classes)}


def _is_bright(bgr):
    """True if a BGR colour is perceptually bright (W3C luminance formula)."""
    b, g, r = bgr
    return (0.299 * r + 0.587 * g + 0.114 * b) > 165


# ── Bounding Box with Corner Brackets ────────────────────────────────────────

def draw_corner_box(img, bbox, color, label, confidence,
                    thickness=1, corner_thick=3, corner_len=14):
    """
    Draws a bounding box with sci-fi corner brackets and a label badge.
    Text colour adapts to badge brightness (black on bright, white on dark).

    Args:
        img          : frame (numpy array)
        bbox         : [x1, y1, x2, y2]
        color        : BGR tuple
        label        : class name string
        confidence   : float 0-1
        thickness    : box line thickness
        corner_thick : corner bracket thickness
        corner_len   : corner bracket length in pixels
    """
    x1, y1, x2, y2 = map(int, bbox)
    L = corner_len

    # thin rectangle
    cv2.rectangle(img, (x1, y1), (x2, y2), color, thickness)

    # corner brackets -- top-left
    cv2.line(img, (x1, y1), (x1 + L, y1), color, corner_thick)
    cv2.line(img, (x1, y1), (x1, y1 + L), color, corner_thick)
    # top-right
    cv2.line(img, (x2, y1), (x2 - L, y1), color, corner_thick)
    cv2.line(img, (x2, y1), (x2, y1 + L), color, corner_thick)
    # bottom-left
    cv2.line(img, (x1, y2), (x1 + L, y2), color, corner_thick)
    cv2.line(img, (x1, y2), (x1, y2 - L), color, corner_thick)
    # bottom-right
    cv2.line(img, (x2, y2), (x2 - L, y2), color, corner_thick)
    cv2.line(img, (x2, y2), (x2, y2 - L), color, corner_thick)

    # label badge
    text = f"{label} {int(confidence * 100)}%"
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale, thick = 0.45, 1
    (tw, th), _ = cv2.getTextSize(text, font, scale, thick)

    # badge position (above box, clamp to screen top)
    by1 = max(y1 - th - 10, 0)
    by2 = by1 + th + 10
    cv2.rectangle(img, (x1, by1), (x1 + tw + 10, by2), color, cv2.FILLED)

    txt_color = (0, 0, 0) if _is_bright(color) else (255, 255, 255)
    cv2.putText(img, text, (x1 + 5, by2 - 4), font, scale, txt_color, thick, cv2.LINE_AA)


# ── HUD Panel (top of screen) ────────────────────────────────────────────────

def draw_hud(img, fps, conf, counts, style):
    """
    Translucent dark banner across the top showing FPS, threshold, and
    active detection counts.

    Args:
        img    : frame
        fps    : current smoothed FPS float
        conf   : current confidence threshold float
        counts : dict { class_name: int }
        style  : dict with bg, alpha, text colour, accent, font settings
    """
    h, w = img.shape[:2]
    hud_h = 75

    # semi-transparent overlay
    overlay = img[0:hud_h, 0:w].copy()
    cv2.rectangle(overlay, (0, 0), (w, hud_h), style['bg'], cv2.FILLED)
    img[0:hud_h, 0:w] = cv2.addWeighted(overlay, style['alpha'],
                                          img[0:hud_h, 0:w],
                                          1 - style['alpha'], 0)

    # accent line
    cv2.line(img, (0, hud_h - 2), (w, hud_h - 2), style['accent'], 2)

    font  = cv2.FONT_HERSHEY_SIMPLEX
    sc    = style['scale']
    tk    = style['thick']
    white = style['text']
    gold  = style['accent']

    # left column
    cv2.putText(img, "SMART CLASSROOM MONITOR",
                (15, 28), font, sc * 1.1, gold, tk + 1, cv2.LINE_AA)
    cv2.putText(img, f"FPS: {fps:.1f}  |  CONF THRESHOLD: {int(conf * 100)}%",
                (15, 55), font, sc * 0.9, white, tk, cv2.LINE_AA)

    # right column -- active detections
    cv2.putText(img, "ACTIVE DETECTIONS",
                (w - 240, 28), font, sc * 0.9, gold, tk, cv2.LINE_AA)

    active = [f"{c.upper()}: {n}" for c, n in counts.items() if n > 0]
    if active:
        text = ", ".join(active[:3])
        if len(active) > 3:
            text += f" (+{len(active)-3})"
        cv2.putText(img, text, (w - 240, 55), font, sc * 0.75, white, tk, cv2.LINE_AA)
    else:
        cv2.putText(img, "NO OBJECTS DETECTED",
                    (w - 240, 55), font, sc * 0.85, (120, 120, 120), tk, cv2.LINE_AA)


# ── Footer Bar (bottom of screen) ────────────────────────────────────────────

def draw_footer(img, style):
    """Translucent bar at the bottom showing keyboard controls."""
    h, w = img.shape[:2]
    fh = 28

    overlay = img[h - fh:h, 0:w].copy()
    cv2.rectangle(overlay, (0, 0), (w, fh), style['bg'], cv2.FILLED)
    img[h - fh:h, 0:w] = cv2.addWeighted(overlay, style['alpha'],
                                           img[h - fh:h, 0:w],
                                           1 - style['alpha'], 0)
    cv2.line(img, (0, h - fh), (w, h - fh), style['accent'], 1)

    text = "[Q] QUIT  |  [S] SCREENSHOT  |  [+] CONF UP  |  [-] CONF DOWN"
    font = cv2.FONT_HERSHEY_SIMPLEX
    sc   = style['scale'] * 0.8
    (tw, th), _ = cv2.getTextSize(text, font, sc, 1)
    tx = max((w - tw) // 2, 10)
    ty = h - (fh - th) // 2
    cv2.putText(img, text, (tx, ty), font, sc, style['text'], 1, cv2.LINE_AA)


# ── Flash Message (screenshot saved, etc.) ───────────────────────────────────

def draw_flash(img, message, frames_left, max_frames=45):
    """Green banner in the centre of the screen that fades out."""
    if frames_left <= 0:
        return
    h, w = img.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX
    sc, tk = 0.7, 2
    (tw, th), _ = cv2.getTextSize(message, font, sc, tk)
    cx, cy = (w - tw) // 2, (h - th) // 2

    alpha = min(frames_left / (max_frames / 2), 1.0)
    px, py = 20, 15
    bx1, by1 = cx - px, cy - th - py
    bx2, by2 = cx + tw + px, cy + py

    roi = img[by1:by2, bx1:bx2].copy()
    green = np.full_like(roi, (40, 200, 40))
    img[by1:by2, bx1:bx2] = cv2.addWeighted(green, 0.8 * alpha,
                                              roi, 1 - 0.8 * alpha, 0)
    cv2.putText(img, message, (cx, cy), font, sc, (255, 255, 255), tk, cv2.LINE_AA)
