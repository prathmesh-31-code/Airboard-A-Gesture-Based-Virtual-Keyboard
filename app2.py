import cv2
import time
import numpy as np
import mediapipe as mp
import json
import os
import re

# -----------------------
# Config
# -----------------------
WIN_NAME = "AirBoard - Virtual Keyboard (with Suggestions)"
REQ_CAM_W, REQ_CAM_H = 1280, 720  # camera request; UI renders at window size

KEY_ROWS = [
    list("QWERTYUIOP"),
    list("ASDFGHJKL"),
    list("ZXCVBNM"),
    ["Space", "Enter"]              # Backspace & Clear will be added below Space
]

KEY_H = 70
ROW_GAP = 12
COL_GAP = 8
TOP_MARGIN = 150
SIDE_MARGIN = 60

PINCH_DIST_PX = 40
PRESS_COOLDOWN = 0.35

# Suggestions
MAX_SUGGESTIONS = 5
SUGGEST_CHIP_H = 56
SUGGEST_CHIP_GAP = 10
SUGGEST_AREA_MARGIN_Y = 14  # vertical gap between text-area and suggestion chips

# -----------------------
# UI palette (BGR)
# -----------------------
PANEL_TINT = (255, 255, 255)
PANEL_ALPHA = 0.20
KEY_FACE = (40, 45, 60)
KEY_HOVER = (96, 160, 255)
KEY_PRESS = (20, 200, 80)
KEY_TEXT = (245, 245, 250)
KEY_OUTLINE = (230, 230, 235)
# New text color for the top text box (cyan in BGR)
TEXT_FG = (0, 230, 255)  # BGR: Blue=0, Green=230, Red=255
CHIP_FACE = (55, 60, 75)
CHIP_HOVER = (130, 170, 255)
CHIP_PRESS = (30, 210, 120)
CHIP_TEXT = (245, 245, 250)
CHIP_OUTLINE = (225, 225, 235)
FONT = cv2.FONT_HERSHEY_SIMPLEX

# -----------------------
# Safe helpers
# -----------------------
def ensure_bgr(img):
    if img is None: return None
    if img.ndim == 2: return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    if img.ndim == 3 and img.shape[2] == 1: return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    if img.ndim == 3 and img.shape[2] == 4: return cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    return img

def clamp_rect(x, y, w, h, W, H):
    x = int(max(0, x)); y = int(max(0, y))
    w = int(max(0, min(w, W - x))); h = int(max(0, min(h, H - y)))
    return None if (w <= 0 or h <= 0) else (x, y, w, h)

def safe_blur_roi(img, x, y, w, h, sigma=15):
    rect = clamp_rect(x, y, w, h, img.shape[1], img.shape[0])
    if rect is None: return False
    x, y, w, h = rect
    roi = img[y:y+h, x:x+w]
    if roi.size == 0: return False
    blur = cv2.GaussianBlur(roi, (0, 0), sigmaX=sigma, sigmaY=sigma)
    img[y:y+h, x:x+w] = blur
    return True

def overlay_roi_alpha(dst, x, y, w, h, src_like, alpha):
    rect = clamp_rect(x, y, w, h, dst.shape[1], dst.shape[0])
    if rect is None: return
    x, y, w, h = rect
    roi = dst[y:y+h, x:x+w]
    src = ensure_bgr(src_like)
    if src.shape[:2] != (h, w):
        src = cv2.resize(src, (w, h), interpolation=cv2.INTER_LINEAR)
    cv2.addWeighted(src, float(alpha), roi, float(1.0 - alpha), 0.0, roi)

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
        cv2.ellipse(img, (x + r, y + r), (r, r), 180, 0, 90, color, thickness, cv2.LINE_AA)
        cv2.ellipse(img, (x2 - r, y + r), (r, r), 270, 0, 90, color, thickness, cv2.LINE_AA)
        cv2.ellipse(img, (x + r, y2 - r), (r, r), 90, 0, 90, color, thickness, cv2.LINE_AA)
        cv2.ellipse(img, (x2 - r, y2 - r), (r, r), 0, 0, 90, color, thickness, cv2.LINE_AA)
        cv2.line(img, (x + r, y), (x2 - r, y), color, thickness, cv2.LINE_AA)
        cv2.line(img, (x + r, y2), (x2 - r, y2), color, thickness, cv2.LINE_AA)
        cv2.line(img, (x, y + r), (x, y2 - r), color, thickness, cv2.LINE_AA)

# -----------------------
# Lexicon & Suggestions
# -----------------------
def load_lexicon():
    """
    Returns a list of (word, score) where higher score = more frequent.
    Tries to load 'wordfreq-en-25000-log.json' if present; otherwise uses a built-in common word list.
    """
    jf = "wordfreq-en-25000-log.json"
    if os.path.exists(jf):
        try:
            data = json.load(open(jf, "r", encoding="utf-8"))
            lex = []
            for w, logf in data:
                score = int(round(np.exp(logf) * 1_000_000))
                if re.match(r"^[a-z]+$", w):
                    lex.append((w, score))
            lex.sort(key=lambda x: x[1], reverse=True)
            return lex
        except Exception:
            pass

    common_words = [
        "the","be","to","of","and","a","in","that","have","it","for","not","on","with","as","you","do","at",
        "this","but","by","from","they","we","say","or","an","will","my","one","all","would","there","their",
        "what","so","up","out","if","about","who","get","which","go","me","when","make","can","like","time",
        "no","just","him","know","take","people","into","year","your","good","some","could","them","see",
        "other","than","then","now","look","only","come","its","over","think","also","back","after","use","two",
        "how","our","work","first","well","way","even","new","want","because","any","these","give","day","most",
        "us","is","are","was","were","had","has","did","does",
        # th* cluster for demos
        "the","this","that","these","those","than","then","there","their","they","them","themselves","therefore",
        "theme","theory","thesis","thick","thin","thing","things","think","thought","though","through","throughout",
        "thrown","throw","three","thrice","thrift","thrive","thrill","threat","thread","throat","throne","thrive",
        "thorough","thousand","thursday","thirty","thirteen","third",
        # extras
        "hello","help","helps","helping","hey","hi","yes","no","okay","ok","thanks","thank","thankful","today",
        "tomorrow","yesterday","before","between","beyond","behind","below","above","around","across",
        "against","during","without","within","while","where","were","whose","which","whom","why","what",
        "when","went","want","wanted","wants","wonder","wonderful","great","awesome","amazing","nice","cool",
        "please","sorry","welcome","email","address","number","name","city","country","state","student","teacher",
        "project","program","python","java","javascript","react","flask","fastapi","server","client","database",
        "table","column","row","query","insert","update","delete","select","index","array","class","object","method",
        "function","variable","loop","break","continue","return","input","output","error","camera","keyboard","mouse",
        "screen","window","click","press","enter","space","clear","backspace"
    ]
    N = len(common_words)
    return [(w, (N - i)) for i, w in enumerate(common_words)]

LEXICON = load_lexicon()

def build_prefix_index(lexicon):
    buckets = {}
    for w, s in lexicon:
        if not w: continue
        c = w[0]
        buckets.setdefault(c, []).append((w, s))
    for c in buckets:
        buckets[c].sort(key=lambda x: x[1], reverse=True)
    return buckets

PREFIX_INDEX = build_prefix_index(LEXICON)

def current_token(text):
    if not text:
        return "", len(text), len(text)
    m = re.search(r"[A-Za-z]+$", text)
    if not m:
        return "", len(text), len(text)
    start, end = m.span()
    tok = text[start:end]
    return tok.lower(), start, end

def case_match(suggestion, original_token):
    if not original_token:
        return suggestion
    if original_token.isupper():
        return suggestion.upper()
    if original_token[0].isupper():
        return suggestion.capitalize()
    return suggestion

def apply_suggestion(text, suggestion):
    tok, start, end = current_token(text)
    if start == end:
        return text + suggestion + " "
    orig = text[start:end]
    sug = case_match(suggestion, orig)
    return text[:start] + sug + " " + text[end:]

def get_suggestions(text, max_n=5):
    prefix, _, _ = current_token(text)
    if not prefix:
        return []
    first = prefix[0]
    bucket = PREFIX_INDEX.get(first, [])
    out = []
    seen = set()
    for w, _ in bucket:
        if w.startswith(prefix) and (w not in seen):
            out.append(w)
            seen.add(w)
            if len(out) >= max_n:
                break
    return out

# -----------------------
# Layout
# -----------------------
def build_layout(render_w, render_h):
    keys = []

    available_w = render_w - 2 * SIDE_MARGIN
    available_h = render_h - TOP_MARGIN - 100  # leave space for text area

    num_rows = len(KEY_ROWS) + 1  # +1 for utility row
    total_gap_h = (num_rows - 1) * ROW_GAP
    available_key_h = available_h - total_gap_h
    key_height = min(KEY_H, available_key_h // num_rows)

    y = TOP_MARGIN
    space_rect = None
    all_key_rects = []

    # Build main keyboard rows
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
            if label == "Space":
                w = int(base_w * space_multiplier)
            elif label == "Enter":
                w = int(base_w * enter_multiplier)
            else:
                w = base_w
            widths.append(w)
            total_width += w

        total_width += total_gaps

        start_x = SIDE_MARGIN + (available_w - total_width) // 2
        x = start_x

        for i, label in enumerate(row):
            w = widths[i]
            rect = (x, y, w, key_height)
            keys.append((label, rect))
            all_key_rects.append(rect)
            if label == "Space":
                space_rect = rect
            x += w + COL_GAP

        y += key_height + ROW_GAP

    # Add utility row (Backspace & Clear) below Space
    if space_rect is not None:
        sx, sy, sw, sh = space_rect
        util_y = y
        gap = COL_GAP
        util_w = (sw - gap) // 2

        left_x = sx

        backspace_rect = (left_x, util_y, util_w, key_height)
        clear_rect = (left_x + util_w + gap, util_y, util_w, key_height)

        keys.append(("Backspace", backspace_rect))
        keys.append(("Clear", clear_rect))
        all_key_rects.extend([backspace_rect, clear_rect])

        y = util_y + key_height + ROW_GAP

    # Calculate panel bounds to encompass all keys with padding
    if all_key_rects:
        min_x = min(rect[0] for rect in all_key_rects)
        min_y = min(rect[1] for rect in all_key_rects)
        max_x = max(rect[0] + rect[2] for rect in all_key_rects)
        max_y = max(rect[1] + rect[3] for rect in all_key_rects)

        pad = 25
        panel_x = max(5, min_x - pad)
        panel_y = max(5, min_y - pad)
        panel_w = min(render_w - 10, max_x - min_x + 2 * pad)
        panel_h = min(render_h - panel_y - 5, max_y - min_y + 2 * pad)
        panel_rect = (panel_x, panel_y, panel_w, panel_h)
    else:
        panel_rect = (SIDE_MARGIN, TOP_MARGIN, available_w, available_h)

    return keys, panel_rect

def draw_keyboard(canvas, keys, hover_idx=None, press_idx=None):
    radius = max(8, canvas.shape[1] // 150)
    font_scale = min(0.9, canvas.shape[1] / 1920.0 * 0.9)

    for idx, (label, (x, y, w, h)) in enumerate(keys):
        face = KEY_FACE
        if idx == hover_idx: face = KEY_HOVER
        if idx == press_idx: face = KEY_PRESS

        draw_round_rect(canvas, (x, y, w, h), radius, face, -1)
        draw_round_rect(canvas, (x, y, w, h), radius, KEY_OUTLINE, 2)

        if label == "Space": text = "SPACE"
        elif label == "Backspace": text = "BKSP"
        elif label == "Enter": text = "ENTER"
        elif label == "Clear": text = "CLEAR"
        else: text = label

        (tw, th), _ = cv2.getTextSize(text, FONT, font_scale, 2)
        tx, ty = x + (w - tw)//2, y + (h + th)//2 - 3
        cv2.putText(canvas, text, (tx, ty), FONT, font_scale, KEY_TEXT, 2, cv2.LINE_AA)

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

# -----------------------
# Suggestions UI
# -----------------------
def build_suggestion_chips(render_w, text_bar_rect, panel_rect, suggestions, font_scale):
    chips = []
    if not suggestions:
        return chips

    tbx, tby, tbw, tbh = text_bar_rect
    px, py, pw, ph = panel_rect

    area_top = tby + tbh + SUGGEST_AREA_MARGIN_Y
    area_bottom = py - SUGGEST_AREA_MARGIN_Y
    if area_bottom <= area_top:
        area_top = py + SUGGEST_AREA_MARGIN_Y
        area_bottom = py + SUGGEST_CHIP_H + 2 * SUGGEST_AREA_MARGIN_Y

    h = SUGGEST_CHIP_H
    y = area_top
    x = SIDE_MARGIN

    padd_x = 20
    for s in suggestions:
        label = s.upper()
        (tw, th), _ = cv2.getTextSize(label, FONT, font_scale, 2)
        w = max(tw + padd_x * 2, 100)
        chips.append((s, (x, y, w, h)))
        x += w + SUGGEST_CHIP_GAP
        if x + w + SIDE_MARGIN > render_w:
            x = SIDE_MARGIN
            y += h + SUGGEST_CHIP_GAP

    return chips

def draw_suggestion_chips(canvas, chips, hover_idx=None, press_idx=None, font_scale=0.7):
    radius = max(10, canvas.shape[1] // 160)
    for i, (label, (x, y, w, h)) in enumerate(chips):
        face = CHIP_FACE
        if i == hover_idx: face = CHIP_HOVER
        if i == press_idx: face = CHIP_PRESS
        draw_round_rect(canvas, (x, y, w, h), radius, face, -1)
        draw_round_rect(canvas, (x, y, w, h), radius, CHIP_OUTLINE, 2)

        text = label.upper()
        (tw, th), _ = cv2.getTextSize(text, FONT, font_scale, 2)
        tx = x + (w - tw) // 2
        ty = y + (h + th) // 2 - 3
        cv2.putText(canvas, text, (tx, ty), FONT, font_scale, CHIP_TEXT, 2, cv2.LINE_AA)

# -----------------------
# MediaPipe Hands
# -----------------------
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)
mp_draw = mp.solutions.drawing_utils

# -----------------------
# App
# -----------------------
cv2.namedWindow(WIN_NAME, cv2.WINDOW_NORMAL)
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, REQ_CAM_W)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, REQ_CAM_H)

typed_text = ""
last_press_time = 0.0

# Initialize window and go fullscreen
ok, frame = cap.read()
if not ok:
    print("Camera not available")
    cap.release()
    raise SystemExit

frame = ensure_bgr(frame)
cv2.imshow(WIN_NAME, frame)
cv2.waitKey(1)
cv2.setWindowProperty(WIN_NAME, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

render_w, render_h = frame.shape[1], frame.shape[0]
keys, panel_rect = build_layout(render_w, render_h)

# placeholders updated per frame
suggestions = []
suggestion_chips = []
hover_key_idx = None
press_key_idx = None
hover_chip_idx = None
press_chip_idx = None

while True:
    ok, frame = cap.read()
    if not ok: break
    frame = ensure_bgr(frame)

    # Update layout if window size changed
    try:
        _, _, win_w, win_h = cv2.getWindowImageRect(WIN_NAME)
        if win_w > 0 and win_h > 0 and (win_w != render_w or win_h != render_h):
            render_w, render_h = win_w, win_h
            keys, panel_rect = build_layout(render_w, render_h)
    except:
        pass

    # Create render canvas
    canvas = cv2.resize(frame, (render_w, render_h), interpolation=cv2.INTER_LINEAR)

    # Glass panel
    px, py, pw, ph = panel_rect
    rect = clamp_rect(px, py, pw, ph, render_w, render_h)
    if rect is not None:
        px, py, pw, ph = rect
        safe_blur_roi(canvas, px, py, pw, ph, sigma=12)
        overlay_roi_alpha(canvas, px, py, pw, ph,
                          np.full((ph, pw, 3), PANEL_TINT, dtype=np.uint8),
                          PANEL_ALPHA)
        draw_round_rect(canvas, (px, py, pw, ph), max(12, render_w // 100), (255, 255, 255), 2)

    # Hand processing
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb)

    hover_key_idx = None
    press_key_idx = None
    hover_chip_idx = None
    press_chip_idx = None

    sx = sy = stx = sty = None

    if results.multi_hand_landmarks:
        hand = results.multi_hand_landmarks[0]
        h_src, w_src = frame.shape[:2]

        # Index tip and thumb tip
        ix = int(hand.landmark[8].x * w_src)
        iy = int(hand.landmark[8].y * h_src)
        tx_ = int(hand.landmark[4].x * w_src)
        ty_ = int(hand.landmark[4].y * h_src)

        sx = int(ix * (render_w / w_src))
        sy = int(iy * (render_h / h_src))
        stx = int(tx_ * (render_w / w_src))
        sty = int(ty_ * (render_h / h_src))

    # Text display area
    chip_w, chip_h = int(0.6 * render_w), max(60, render_h // 18)
    cx, cy = (render_w - chip_w) // 2, 30  # Center the text area

    rect = clamp_rect(cx, cy, chip_w, chip_h, render_w, render_h)
    if rect is not None:
        cx, cy, cw, ch = rect
        safe_blur_roi(canvas, cx, cy, cw, ch, sigma=8)
        overlay_roi_alpha(canvas, cx, cy, cw, ch,
                          np.full((ch, cw, 3), (255, 255, 255), dtype=np.uint8),
                          0.15)
        draw_round_rect(canvas, (cx, cy, cw, ch), max(12, render_w // 120), (255, 255, 255), 2)

        font_scale_bar = min(0.8, render_w / 1920.0 * 0.8)
        cv2.putText(canvas, "Typed:", (cx + 20, cy + ch//2 + 8), FONT, font_scale_bar, TEXT_FG, 2, cv2.LINE_AA)

        # Show typed text (last 2 lines)
        lines = typed_text.splitlines()[-2:] if typed_text else [""]
        for i, line in enumerate(lines):
            max_chars = max(1, (cw - 140) // 12)  # Estimate character width
            if len(line) > max_chars:
                line = line[-max_chars:]  # Show end of long lines
            cv2.putText(canvas, line, (cx + 140, cy + ch//2 + 8 + i * 25), FONT, font_scale_bar, TEXT_FG, 2, cv2.LINE_AA)

        # Build suggestions for current token
        suggestions = get_suggestions(typed_text, max_n=MAX_SUGGESTIONS)

        # Build chips layout between text bar and panel
        chip_font_scale = min(0.72, render_w / 1920.0 * 0.72)
        suggestion_chips = build_suggestion_chips(render_w, (cx, cy, cw, ch), panel_rect, suggestions, chip_font_scale)

        # Hover chips first
        if sx is not None and sy is not None:
            for i, (_, r) in enumerate(suggestion_chips):
                if point_in_rect(sx, sy, r):
                    hover_chip_idx = i
                    break

    # Hover keys if no chip hovered
    if hover_chip_idx is None and sx is not None and sy is not None:
        for i, (_, rect_k) in enumerate(keys):
            if point_in_rect(sx, sy, rect_k):
                hover_key_idx = i
                break

    # Pinch detection
    if sx is not None and sy is not None and stx is not None and sty is not None:
        dist = np.hypot(sx - stx, sy - sty)
        now = time.time()
        if dist < PINCH_DIST_PX and (now - last_press_time) > PRESS_COOLDOWN:
            if hover_chip_idx is not None and 0 <= hover_chip_idx < len(suggestion_chips):
                press_chip_idx = hover_chip_idx
                label, _ = suggestion_chips[press_chip_idx]
                typed_text = apply_suggestion(typed_text, label)
                last_press_time = now
            elif hover_key_idx is not None:
                press_key_idx = hover_key_idx
                label, _ = keys[press_key_idx]
                typed_text = handle_key(typed_text, label)
                last_press_time = now

    # Fingertip marker
    if sx is not None and sy is not None:
        cv2.circle(canvas, (sx, sy), max(8, render_w // 180), (0, 255, 180), -1, cv2.LINE_AA)

    # Draw keyboard and suggestion chips
    draw_keyboard(canvas, keys, hover_idx=hover_key_idx, press_idx=press_key_idx)
    draw_suggestion_chips(canvas, suggestion_chips, hover_idx=hover_chip_idx, press_idx=press_chip_idx,
                          font_scale=min(0.72, render_w / 1920.0 * 0.72))

    # Present
    cv2.imshow(WIN_NAME, canvas)
    if (cv2.waitKey(1) & 0xFF) in (27, ord('q')):
        break

cap.release()
cv2.destroyAllWindows()
