"""
Quick diagnostic: drop an image path below and run
  venv\Scripts\python.exe test_easyocr.py
to see exactly what EasyOCR detects on your image.
"""
import sys, cv2, easyocr, numpy as np

IMG_PATH = sys.argv[1] if len(sys.argv) > 1 else None
if not IMG_PATH:
    print("Usage:  venv\\Scripts\\python.exe test_easyocr.py <path_to_image>")
    sys.exit(1)

img_bgr = cv2.imread(IMG_PATH)
if img_bgr is None:
    print(f"ERROR: Could not load '{IMG_PATH}'")
    sys.exit(1)

print(f"Image shape: {img_bgr.shape}")

# --- same preprocessing as pipeline ---
gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
h, w = gray.shape
if w < 1200:
    scale = 1200 / w
    gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_LANCZOS4)
    print(f"Upscaled to: {gray.shape}")
gray = cv2.fastNlMeansDenoising(gray, h=8, templateWindowSize=7, searchWindowSize=15)
gray = cv2.equalizeHist(gray)
clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
gray = clahe.apply(gray)
blurred = cv2.GaussianBlur(gray, (0, 0), sigmaX=1.5)
gray = cv2.addWeighted(gray, 1.4, blurred, -0.4, 0)
enhanced_bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
cv2.imwrite("debug_enhanced.png", enhanced_bgr)
print("Enhanced image saved to: debug_enhanced.png")

print("\nLoading EasyOCR reader ...")
reader = easyocr.Reader(['en'], gpu=False, verbose=True)

print("\n--- Test 1: on enhanced image (pipeline default) ---")
r1 = reader.readtext(enhanced_bgr, detail=1, paragraph=False,
                     text_threshold=0.4, low_text=0.3, width_ths=0.7)
print(f"Results: {r1}")

print("\n--- Test 2: more sensitive params ---")
r2 = reader.readtext(enhanced_bgr, detail=1, paragraph=False,
                     text_threshold=0.2, low_text=0.2,
                     contrast_ths=0.05, adjust_contrast=0.7)
print(f"Results: {r2}")

print("\n--- Test 3: on ORIGINAL image (no preprocessing) ---")
r3 = reader.readtext(img_bgr, detail=1, paragraph=False,
                     text_threshold=0.3, low_text=0.2, width_ths=0.5)
print(f"Results: {r3}")

print("\nDone.")
