import cv2
import time
import numpy as np
import mediapipe as mp

# -----------------------
# Config
# -----------------------
WIN_NAME = "AirBoard- A gesture based keyboard interface"
REQ_CAM_W, REQ_CAM_H = 1280, 720

KEY_ROWS = [
    list("QWERTYUIOP"),
    list("ASDFGHJKL"),
    list("ZXCVBNM"),
    ["Space", "Enter"]
]

KEY_H = 70
ROW_GAP = 12
COL_GAP = 8
TOP_MARGIN = 100
SIDE_MARGIN = 60

PINCH_DIST_RATIO = 0.009  # adaptive threshold (4.5% of width)
PRESS_COOLDOWN = 2

# Colors and fonts
BG_COLOR = (0, 0, 0)
KEY_FACE = (40, 45, 60)
KEY_HOVER = (96, 160, 255)
KEY_PRESS = (20, 200, 80)
KEY_TEXT = (245, 245, 250)
KEY_OUTLINE = (230, 230, 235)
TEXT_FG = (245, 245, 250)
FONT = cv2.FONT_HERSHEY_SIMPLEX

# -----------------------
# Helpers
# -----------------------
def draw_round_rect(img, rect, radius, color, thickness=-1):
    x, y, w, h = rect
    r = max(1, int(radius)); x2, y2 = x + w, y + h
    if thickness < 0:
        cv2.rectangle(img, (x + r, y), (x2 - r, y2), color, -1, cv2.LINE_AA)
        cv2.rectangle(img, (x, y + r), (x2, y2 - r), color, -1, cv2.LINE_AA)
        cv2.circle(img, (x + r, y + r), r, color, -1, cv2.LINE_AA)
        cv2.circle(img, (x2 - r, y + r), r, color, -1, cv2.LINE_AA)
        cv2.circle(img, (x + r, y2 - r), r, color, -1, cv2.LINE_AA)
        cv2.circle(img, (x2 - r, y2 - r), r, color, -1, cv2.LINE_AA)
    else:
        cv2.rectangle(img, (x, y), (x2, y2), color, thickness, cv2.LINE_AA)

def point_in_rect(px, py, rect):
    x, y, w, h = rect
    return (x <= px <= x + w) and (y <= py <= y + h)

def handle_key(typed_text, label):
    if label == "Space": return typed_text + " "
    if label == "Backspace": return typed_text[:-1] if typed_text else typed_text
    if label == "Enter": return typed_text + "\n"
    if label == "Clear": return ""
    if len(label) == 1: return typed_text + label
    return typed_text

def build_layout(render_w, render_h):
    keys = []
    available_w = render_w - 2 * SIDE_MARGIN
    available_h = render_h - TOP_MARGIN - 250
    num_rows = len(KEY_ROWS) + 1
    total_gap_h = (num_rows - 1) * ROW_GAP
    available_key_h = available_h - total_gap_h
    key_height = min(KEY_H, available_key_h // num_rows)
    y = TOP_MARGIN
    space_rect = None

    for row in KEY_ROWS:
        total_gaps = (len(row) - 1) * COL_GAP
        usable_w = available_w - total_gaps
        regular_keys = len([k for k in row if k not in ["Space", "Enter"]])
        space_multiplier = 3 if "Space" in row else 0
        enter_multiplier = 1.5 if "Enter" in row else 0
        total_units = regular_keys + space_multiplier + enter_multiplier
        base_w = max(50, int(usable_w / total_units))

        widths = []
        total_width = 0
        for label in row:
            if label == "Space": w = int(base_w * space_multiplier)
            elif label == "Enter": w = int(base_w * enter_multiplier)
            else: w = base_w
            widths.append(w); total_width += w
        total_width += total_gaps
        start_x = SIDE_MARGIN + (available_w - total_width) // 2
        x = start_x
        for i, label in enumerate(row):
            w = widths[i]
            rect = (x, y, w, key_height)
            keys.append((label, rect))
            if label == "Space": space_rect = rect
            x += w + COL_GAP
        y += key_height + ROW_GAP

    if space_rect is not None:
        sx, sy, sw, sh = space_rect
        util_y = y
        gap = COL_GAP
        util_w = (sw - gap) // 2
        backspace_rect = (sx, util_y, util_w, key_height)
        clear_rect = (sx + util_w + gap, util_y, util_w, key_height)
        keys.append(("Backspace", backspace_rect))
        keys.append(("Clear", clear_rect))
        y = util_y + key_height + ROW_GAP

    return keys, (SIDE_MARGIN, TOP_MARGIN, available_w, available_h)

def draw_keyboard(canvas, keys, hover_idx=None, press_idx=None):
    radius = max(8, canvas.shape[1] // 150)
    font_scale = min(0.9, canvas.shape[1] / 1920.0 * 0.9)
    for idx, (label, (x, y, w, h)) in enumerate(keys):
        face = KEY_FACE
        if idx == hover_idx: face = KEY_HOVER
        if idx == press_idx: face = KEY_PRESS
        draw_round_rect(canvas, (x, y, w, h), radius, face, -1)
        draw_round_rect(canvas, (x, y, w, h), radius, KEY_OUTLINE, 2)
        text = label if label not in ["Space", "Backspace", "Enter", "Clear"] else {
            "Space": "SPACE", "Backspace": "BKSP", "Enter": "ENTER", "Clear": "CLEAR"
        }[label]
        (tw, th), _ = cv2.getTextSize(text, FONT, font_scale, 2)
        tx, ty = x + (w - tw)//2, y + (h + th)//2 - 3
        cv2.putText(canvas, text, (tx, ty), FONT, font_scale, KEY_TEXT, 2, cv2.LINE_AA)

# -----------------------
# MediaPipe Hands
# -----------------------
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.6,
    min_tracking_confidence=0.6
)

# -----------------------
# App
# -----------------------
cv2.namedWindow(WIN_NAME, cv2.WINDOW_NORMAL)
typed_text = ""
last_press_time = 0.0
render_w, render_h = REQ_CAM_W, REQ_CAM_H
keys, panel_rect = build_layout(render_w, render_h)
cap = cv2.VideoCapture(0)

prev_sx, prev_sy = 0, 0
prev_dist = 0
pinch_counter = 0

while True:
    ok, frame = cap.read()
    if not ok:
        frame = np.zeros((REQ_CAM_H, REQ_CAM_W, 3), dtype=np.uint8)

    canvas = np.zeros((render_h, render_w, 3), dtype=np.uint8)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb)

    hover_idx = None
    press_idx = None

    if results.multi_hand_landmarks:
        hand = results.multi_hand_landmarks[0]
        h_src, w_src = frame.shape[:2]
        ix = int((1 - hand.landmark[8].x) * w_src)
        iy = int(hand.landmark[8].y * h_src)
        tx = int((1 - hand.landmark[4].x) * w_src)
        ty = int(hand.landmark[4].y * h_src)

        sx = int(ix * (render_w / w_src))
        sy = int(iy * (render_h / h_src))

        # Smooth fingertip position
        if prev_sx != 0 and prev_sy != 0:
            sx = int(0.7 * prev_sx + 0.3 * sx)
            sy = int(0.7 * prev_sy + 0.3 * sy)
        prev_sx, prev_sy = sx, sy

        for i, (_, rect_k) in enumerate(keys):
            if point_in_rect(sx, sy, rect_k):
                hover_idx = i
                break

        # Smooth pinch distance
        dist = np.hypot(ix - tx, iy - ty)
        dist = 0.7 * prev_dist + 0.3 * dist
        prev_dist = dist

        # ---- Improved pinch detection ----
        now = time.time()
        pinch_threshold_low = 0.035 * render_w   # must go below this to pinch
        pinch_threshold_high = 0.05 * render_w   # must go above this to reset

        # Detect pinch start / release
        is_pinch = dist < pinch_threshold_low
        is_unpinch = dist > pinch_threshold_high

        # Maintain state
        if is_pinch:
            pinch_counter += 1
        elif is_unpinch:
            pinch_counter = 0  # reset after fingers separate

        # Trigger key only if pinch held steady for enough frames
        if hover_idx is not None and pinch_counter > 5 and (now - last_press_time) > PRESS_COOLDOWN:
            press_idx = hover_idx
            label, _ = keys[press_idx]
            typed_text = handle_key(typed_text, label)
            last_press_time = now
            pinch_counter = 0


    # Draw keyboard and fingertip marker
    draw_keyboard(canvas, keys, hover_idx=hover_idx, press_idx=press_idx)
    if prev_sx and prev_sy:
        cv2.circle(canvas, (prev_sx, prev_sy), 12, (0, 255, 180), -1, cv2.LINE_AA)

    # Text area
    box_h = 200
    box_y = render_h - box_h - 20
    draw_round_rect(canvas, (SIDE_MARGIN, box_y, render_w - 2*SIDE_MARGIN, box_h), 20, (30, 30, 30), -1)
    draw_round_rect(canvas, (SIDE_MARGIN, box_y, render_w - 2*SIDE_MARGIN, box_h), 20, (255, 255, 255), 2)
    font_scale = min(0.8, render_w / 1920.0 * 0.8)
    cv2.putText(canvas, "Typed:", (SIDE_MARGIN + 20, box_y + 50), FONT, font_scale, TEXT_FG, 2, cv2.LINE_AA)

    lines = typed_text.split("\n")[-5:] if typed_text else [""]
    for i, line in enumerate(lines):
        cv2.putText(canvas, line, (SIDE_MARGIN + 150, box_y + 50 + (i+1)*30), FONT, font_scale, TEXT_FG, 2, cv2.LINE_AA)

    cv2.imshow(WIN_NAME, canvas)
    if (cv2.waitKey(1) & 0xFF) in (27, ord('q')):
        break

cap.release()
cv2.destroyAllWindows()
