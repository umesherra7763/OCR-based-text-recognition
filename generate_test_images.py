"""
generate_test_images.py
-----------------------
Generates synthetic degraded text images for testing the OCR pipeline.
Run this script to create sample images in tests/sample_images/

Usage:
    python generate_test_images.py

Author: [Your Name]
"""

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import os

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), 'tests', 'sample_images')
os.makedirs(OUTPUT_DIR, exist_ok=True)


def make_clean_image(text_lines, size=(640, 200), font_size=32):
    """Create a clean white image with black text."""
    img = Image.new('RGB', size, color=(255, 255, 255))
    draw = ImageDraw.Draw(img)
    y = 20
    for line in text_lines:
        draw.text((20, y), line, fill=(30, 30, 30))
        y += font_size + 10
    return np.array(img)


def add_gaussian_noise(img, sigma=25):
    noise = np.random.normal(0, sigma, img.shape).astype(np.int16)
    noisy = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    return noisy


def add_blur(img, ksize=5):
    return cv2.GaussianBlur(img, (ksize, ksize), 0)


def add_low_contrast(img, factor=0.4, offset=120):
    low = (img.astype(np.float32) * factor + offset).clip(0, 255).astype(np.uint8)
    return low


def add_skew(img, angle=8):
    h, w = img.shape[:2]
    center = (w // 2, h // 2)
    M = cv2.getRotationMatrix2D(center, angle, 1.0)
    return cv2.warpAffine(img, M, (w, h), borderValue=(255, 255, 255))


def save(img_array, name):
    path = os.path.join(OUTPUT_DIR, name)
    cv2.imwrite(path, cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR))
    print(f"  Saved: {path}")


def main():
    sample_text = [
        "The quick brown fox",
        "jumps over the lazy dog.",
        "OCR Confidence Test — 2024"
    ]

    print("Generating test images...")

    # Clean baseline
    clean = make_clean_image(sample_text)
    save(clean, "01_clean.png")

    # Noisy
    noisy = add_gaussian_noise(clean, sigma=30)
    save(noisy, "02_gaussian_noise.png")

    # Blurry
    blurry = add_blur(clean, ksize=7)
    save(blurry, "03_blurred.png")

    # Low contrast
    low_c = add_low_contrast(clean)
    save(low_c, "04_low_contrast.png")

    # Skewed
    skewed = add_skew(clean, angle=10)
    save(skewed, "05_skewed.png")

    # Combined degradations
    combined = add_gaussian_noise(add_blur(add_low_contrast(clean), ksize=3), sigma=20)
    combined = add_skew(combined, angle=5)
    save(combined, "06_combined_degradation.png")

    print(f"\nDone — {len(os.listdir(OUTPUT_DIR))} images in {OUTPUT_DIR}")
    print("Upload any of these to the dashboard to test the pipeline.")


if __name__ == '__main__':
    main()
