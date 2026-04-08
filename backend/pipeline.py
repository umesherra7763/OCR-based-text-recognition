"""
pipeline.py
-----------
OCR pipeline for Confidence-Aware OCR Dashboard.
Handles image preprocessing, OCR execution, and confidence extraction.
"""

import os
import sys
import cv2
import numpy as np
import pytesseract
from PIL import Image
import base64
import math

# ── Tesseract path (Windows) ──────────────────────────────────────────────────
_TESSERACT_PATH = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
if sys.platform.startswith("win") and os.path.isfile(_TESSERACT_PATH):
    pytesseract.pytesseract.tesseract_cmd = _TESSERACT_PATH

# ── Confidence thresholds ─────────────────────────────────────────────────────
CONF_HIGH   = 80
CONF_MEDIUM = 50


# ─────────────────────────────────────────────────────────────────────────────
# IMAGE PREPROCESSING
# ─────────────────────────────────────────────────────────────────────────────

def preprocess_image(image_input):
    """
    Load and upscale the image.  Returns original (upscaled) and a binarized
    version for the enhanced display panel.

    Returns dict with keys:
        original_cv  — upscaled BGR image (raw, used for OCR variants)
        enhanced_cv  — binarized BGR image (display only)
    """
    # Load
    if isinstance(image_input, str):
        img = cv2.imread(image_input)
    elif isinstance(image_input, np.ndarray):
        img = image_input.copy()
    elif isinstance(image_input, Image.Image):
        img = cv2.cvtColor(np.array(image_input), cv2.COLOR_RGB2BGR)
    else:
        raise ValueError("image_input must be filepath, numpy array, or PIL Image")

    if img is None:
        raise FileNotFoundError(f"Could not read image: {image_input}")

    # Upscale so Tesseract has enough pixels (target ≥ 1200 px wide)
    h, w = img.shape[:2]
    scale = max(1.0, 1200 / w)
    if scale > 1.0:
        img = cv2.resize(img, None, fx=scale, fy=scale,
                         interpolation=cv2.INTER_LANCZOS4)

    # Enhanced display: grayscale → binarize
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray_d = cv2.fastNlMeansDenoising(gray, h=10)
    clahe  = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    gray_d = clahe.apply(gray_d)
    _, binary = cv2.threshold(gray_d, 0, 255,
                               cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    enhanced = cv2.cvtColor(binary, cv2.COLOR_GRAY2BGR)

    return {
        'original_cv': img,
        'enhanced_cv': enhanced,
    }


# ─────────────────────────────────────────────────────────────────────────────
# OCR CORE
# ─────────────────────────────────────────────────────────────────────────────

def _run_tesseract(image_cv, psm):
    """
    Single Tesseract call with plate-character whitelist.
    Returns list of word dicts.
    """
    # Whitelist: only plate-relevant chars; eliminates most noise output
    cfg = (f"--oem 1 --psm {psm} "
           "-c tessedit_char_whitelist="
           "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789- ")

    if len(image_cv.shape) == 3:
        pil = Image.fromarray(cv2.cvtColor(image_cv, cv2.COLOR_BGR2RGB))
    else:
        pil = Image.fromarray(image_cv)

    try:
        data = pytesseract.image_to_data(
            pil, config=cfg, output_type=pytesseract.Output.DICT)
    except Exception as e:
        print(f"[pipeline] Tesseract PSM {psm} error: {e}")
        return []

    words = []
    for i in range(len(data['text'])):
        word = data['text'][i].strip()
        conf = int(data['conf'][i])
        if not word or conf < 0:
            continue
        words.append({
            'word':     word,
            'confidence': conf,
            'x':        data['left'][i],
            'y':        data['top'][i],
            'w':        data['width'][i],
            'h':        data['height'][i],
            'line_num': data['line_num'][i],
            'word_num': data['word_num'][i],
        })
    return words


def _plate_score(words):
    """
    Score a word list by how plate-like it is.

    Rule: (number of alphanumeric chars) × confidence, for words with conf≥30.

    Why this works:
      - "I" misread from a dark blob  → 1 alphanum × 90 conf = 90 pts
      - "WH" from a real plate        → 2 alphanum × 70 conf = 140 pts  ← wins
      - "3040" from a real plate      → 4 alphanum × 85 conf = 340 pts
    Multi-character plate text always beats single-char noise detections.
    """
    score = 0
    for w in words:
        if w['confidence'] < 30:
            continue
        alphanums = sum(1 for c in w['word'] if c.isalnum())
        score += alphanums * w['confidence']
    return score


def _build_variants(original_bgr):
    """
    Build 6 preprocessed image variants from the upscaled original.
    Each variant targets a different image condition.
    """
    gray = cv2.cvtColor(original_bgr, cv2.COLOR_BGR2GRAY)

    # 1. CLAHE — local contrast (uneven/day lighting)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    v1 = clahe.apply(gray)

    # 2. Histogram equalization + sharpen (dark/night images)
    v2 = cv2.equalizeHist(gray)
    blur = cv2.GaussianBlur(v2, (0, 0), sigmaX=1.5)
    v2 = cv2.addWeighted(v2, 1.5, blur, -0.5, 0)

    # 3. Adaptive threshold — dark text on white (Tesseract's preference)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    v3 = cv2.adaptiveThreshold(
        blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY, 31, 10)

    # 4. Inverted adaptive — for night plates (white/reflective chars on dark bg)
    v4 = cv2.bitwise_not(v3)

    # 5. Otsu threshold
    _, v5 = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    def to_bgr(g):
        return cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)

    return [
        ('clahe',    to_bgr(v1)),
        ('histeq',   to_bgr(v2)),
        ('adaptive', to_bgr(v3)),
        ('inverted', to_bgr(v4)),    # ← key for night plates
        ('otsu',     to_bgr(v5)),
        ('original', original_bgr),
    ]


def run_ocr(image_cv, config=None):
    """
    Try 4 PSM modes on image_cv; return word list with best plate score.
    (config arg kept for API compatibility — ignored internally.)
    """
    best_words, _ = _best_ocr(image_cv)
    return best_words


def _best_ocr(image_cv):
    """Try PSM 7, 6, 11, 8 on one image; return (best_words, best_score)."""
    best_words, best_score = [], -1
    for psm in [7, 6, 11, 8]:
        words = _run_tesseract(image_cv, psm)
        score = _plate_score(words)
        preview = ' '.join(w['word'] for w in words)
        print(f"[pipeline]   PSM {psm}: score={score:5d}  '{preview}'")
        if score > best_score:
            best_score, best_words = score, words
    return best_words, best_score


# ─────────────────────────────────────────────────────────────────────────────
# MAIN PIPELINE
# ─────────────────────────────────────────────────────────────────────────────

def run_full_pipeline(image_input):
    """
    Main OCR pipeline.

    Strategy:
      1. Load + upscale the image
      2. Build 6 preprocessing variants (clahe / histeq / adaptive /
         inverted / otsu / original)
      3. For EACH variant run 4 Tesseract PSM modes → 24 total attempts
      4. Score by:  Σ (alphanumeric_chars × confidence)
         → plate text always beats single-char noise blobs
      5. Champion word list → BOTH the overlay images AND extracted text
         → display is ALWAYS consistent (boxes match text)
    """
    result      = preprocess_image(image_input)
    original_cv = result['original_cv']
    enhanced_cv = result['enhanced_cv']

    # Extra upscale for very small crops (e.g. user-cropped plate region)
    h, w = original_cv.shape[:2]
    if w < 400:
        scale = 400 / w
        original_cv = cv2.resize(original_cv, None, fx=scale, fy=scale,
                                  interpolation=cv2.INTER_LANCZOS4)
        enhanced_cv = cv2.resize(enhanced_cv, None, fx=scale, fy=scale,
                                  interpolation=cv2.INTER_LANCZOS4)
        print(f"[pipeline] Crop detected — upscaled {scale:.1f}× "
              f"to {original_cv.shape[1]}×{original_cv.shape[0]}")

    variants = _build_variants(original_cv)

    champion_words, champion_score = [], -1

    for name, img in variants:
        print(f"[pipeline] Variant '{name}':")
        words, score = _best_ocr(img)
        if score > champion_score:
            champion_score, champion_words = score, words

    text = _words_to_text(champion_words)
    print(f"[pipeline] ✓ Final (score={champion_score}): '{text}'")

    # Same word list annotates BOTH display images
    ann_original = _draw_annotations(original_cv.copy(), champion_words)
    ann_enhanced = _draw_annotations(enhanced_cv.copy(), champion_words)

    stats = compute_stats(champion_words)

    return {
        'original_b64':           image_to_base64(original_cv),
        'enhanced_b64':           image_to_base64(enhanced_cv),
        'annotated_original_b64': image_to_base64(ann_original),
        'annotated_enhanced_b64': image_to_base64(ann_enhanced),
        'original_words':         champion_words,
        'enhanced_words':         champion_words,
        'original_stats':         stats,
        'enhanced_stats':         stats,
        'original_text':          text,
        'enhanced_text':          text,
        'ocr_engine':             'Tesseract (multi-variant)',
    }


# ─────────────────────────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def _draw_annotations(img_bgr, word_data):
    """Draw color-coded boxes AND recognised text on a BGR image."""
    for word in word_data:
        r, g, b = get_confidence_color(word['confidence'])
        color   = (b, g, r)
        x, y, bw, bh = word['x'], word['y'], word['w'], word['h']
        cv2.rectangle(img_bgr, (x, y), (x + bw, y + bh), color, 2)
        cv2.putText(img_bgr, word['word'],
                    (x, max(y - 4, 12)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1, cv2.LINE_AA)
    return img_bgr


def _words_to_text(word_data):
    """Reconstruct plain text from word list, preserving line breaks."""
    if not word_data:
        return ""
    lines = {}
    for w in word_data:
        lines.setdefault(w['line_num'], []).append(w['word'])
    return "\n".join(" ".join(lines[k]) for k in sorted(lines))


def get_confidence_color(conf):
    if conf >= CONF_HIGH:     return (34, 197, 94)
    elif conf >= CONF_MEDIUM: return (234, 179, 8)
    else:                     return (239, 68, 68)


def get_confidence_label(conf):
    if conf >= CONF_HIGH:     return "high"
    elif conf >= CONF_MEDIUM: return "medium"
    return "low"


def compute_stats(word_data):
    if not word_data:
        return {'avg_confidence': 0, 'high_count': 0, 'medium_count': 0,
                'low_count': 0, 'total_words': 0,
                'high_pct': 0, 'medium_pct': 0, 'low_pct': 0}
    total  = len(word_data)
    high   = sum(1 for w in word_data if w['confidence'] >= CONF_HIGH)
    medium = sum(1 for w in word_data if CONF_MEDIUM <= w['confidence'] < CONF_HIGH)
    low    = sum(1 for w in word_data if w['confidence'] < CONF_MEDIUM)
    avg    = sum(w['confidence'] for w in word_data) / total
    return {
        'avg_confidence': round(avg, 1),
        'high_count':   high,   'medium_count': medium, 'low_count':   low,
        'total_words':  total,
        'high_pct':   round(high   / total * 100, 1),
        'medium_pct': round(medium / total * 100, 1),
        'low_pct':    round(low    / total * 100, 1),
    }


def image_to_base64(image_cv, format=".png"):
    _, buffer = cv2.imencode(format, image_cv)
    return base64.b64encode(buffer).decode('utf-8')
