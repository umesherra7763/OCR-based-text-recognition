# Confidence-Aware OCR for Degraded Text Images with Visual Error Highlighting

![Python](https://img.shields.io/badge/Python-3.9%2B-blue)
![Flask](https://img.shields.io/badge/Flask-3.0-green)
![OpenCV](https://img.shields.io/badge/OpenCV-4.8-orange)
![Tesseract](https://img.shields.io/badge/Tesseract-5.x-red)
![License](https://img.shields.io/badge/License-MIT-lightgrey)

> A Digital Image Processing course project that extracts text from degraded images,
> quantifies OCR confidence per word, and presents results through an interactive
> web dashboard with visual error highlighting.

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [Key Features](#2-key-features)
3. [System Architecture](#3-system-architecture)
4. [Project Structure](#4-project-structure)
5. [Installation & Setup](#5-installation--setup)
6. [Running the Application](#6-running-the-application)
7. [How It Works](#7-how-it-works)
8. [Dashboard Walkthrough](#8-dashboard-walkthrough)
9. [Configuration](#9-configuration)
10. [Running Tests](#10-running-tests)
11. [Sample Results](#11-sample-results)
12. [Technologies Used](#12-technologies-used)
13. [Limitations & Future Work](#13-limitations--future-work)
14. [Authors](#14-authors)

---

## 1. Project Overview

Conventional OCR systems treat recognition as a binary task: text is either extracted or it is not. They provide no indication of how *reliable* the extracted text is, especially when the input image is degraded by blur, noise, low contrast, stains, or distortion.

This project addresses that gap by building a **confidence-aware** OCR pipeline:

- Images are pre-processed through a multi-stage enhancement pipeline before OCR
- Each recognized word receives a **confidence score** (0–100) from Tesseract
- Words are **visually highlighted** on the image using color-coded bounding boxes (green/yellow/red)
- A **before-vs-after comparison** shows the quantitative improvement from preprocessing
- An interactive **web dashboard** presents all results in one unified interface

---

## 2. Key Features

| Feature | Description |
|---|---|
| Multi-stage preprocessing | Grayscale → Upscale → Denoise → CLAHE → Sharpen → Binarize → Morph open → Deskew |
| Per-word confidence scoring | Tesseract TSV output parsed to extract confidence per token |
| Visual error highlighting | Color-coded bounding boxes: green ≥ 80%, yellow 50–79%, red < 50% |
| Before / after comparison | Side-by-side images + stats showing improvement from preprocessing |
| Confidence distribution chart | Bar chart showing % of words at each confidence tier |
| Word-level report table | Searchable, filterable table of every recognized word and its score |
| Highlighted text view | Inline HTML coloring of extracted text by confidence level |
| Interactive web dashboard | Single-page Flask app — upload, **crop region of interest**, process, explore results |

---

## 3. System Architecture

```
User Browser
     │
     │  HTTP (upload image)
     ▼
┌──────────────────────────────────────────┐
│            Flask Web Server              │
│                 app.py                   │
│  POST /process  │  GET /  │  GET /health │
└────────┬─────────────────────────────────┘
         │
         ▼
┌──────────────────────────────────────────┐
│           OCR Pipeline (pipeline.py)     │
│                                          │
│  preprocess_image()                      │
│    → grayscale                           │
│    → upscale (≥300 DPI)                  │
│    → fastNlMeans denoise                 │
│    → CLAHE contrast                      │
│    → unsharp mask (sharpening)           │
│    → Otsu binarize (adaptive fallback)   │
│    → morphological opening               │
│    → Hough deskew                        │
│                                          │
│  run_ocr_two_pass()                      │
│    → Pass 1: sparse full-image (PSM 11)  │
│    → Pass 2: crop + upscale + re-read    │
│    → per-word confidence scores          │
│    → bounding box coordinates            │
│                                          │
│  draw_annotations()                      │
│    → color-coded bounding boxes          │
│                                          │
│  compute_stats()                         │
│    → avg confidence, tier percentages    │
└──────────────────────────────────────────┘
         │
         │  JSON response (base64 images + word data)
         ▼
┌──────────────────────────────────────────┐
│         Frontend Dashboard               │
│    index.html + style.css + dashboard.js │
│                                          │
│  • Side-by-side image viewer             │
│  • Confidence bar charts                 │
│  • Highlighted text panels               │
│  • Word-level table with search/filter   │
└──────────────────────────────────────────┘
```

---

## 4. Project Structure

```
ocr_project/
│
├── backend/
│   ├── app.py              # Flask application & API routes
│   └── pipeline.py         # Core OCR pipeline (preprocessing + OCR + stats)
│
├── frontend/
│   ├── templates/
│   │   └── index.html      # Dashboard HTML
│   └── static/
│       ├── css/
│       │   └── style.css   # Dashboard styles
│       └── js/
│           └── dashboard.js # Frontend logic
│
├── tests/
│   ├── test_pipeline.py    # Unit tests
│   └── sample_images/      # Place test images here
│
├── docs/
│   └── PROJECT_REPORT.md   # Full technical report
│
├── requirements.txt
└── README.md
```

---

## 5. Installation & Setup

### Prerequisites

- Python 3.9 or higher
- Tesseract OCR engine (must be installed separately)

### Step 1 — Install Tesseract

**Ubuntu / Debian:**
```bash
sudo apt-get update
sudo apt-get install tesseract-ocr
```

**macOS (Homebrew):**
```bash
brew install tesseract
```

**Windows:**
Download the installer from: https://github.com/UB-Mannheim/tesseract/wiki
Add the installation directory (e.g. `C:\Program Files\Tesseract-OCR`) to your system PATH.

Verify installation:
```bash
tesseract --version
```

### Step 2 — Clone / set up the project

```bash
cd ocr_project
```

### Step 3 — Create a virtual environment (recommended)

```bash
python -m venv venv

# Activate:
source venv/bin/activate        # macOS / Linux
venv\Scripts\activate           # Windows
```

### Step 4 — Install Python dependencies

```bash
pip install -r requirements.txt
```

---

## 6. Running the Application

```bash
cd backend
python app.py
```

Open your browser at: **http://localhost:5000**

To stop the server: `Ctrl + C`

---

## 7. How It Works

### Image Preprocessing Pipeline

The raw input image goes through eight sequential enhancement steps before OCR is performed:

1. **Grayscale conversion** — reduces color information to a single channel, simplifying subsequent processing
2. **Upscaling** — images smaller than 1500px are upscaled 2–3× using cubic interpolation; this is the single biggest accuracy booster as Tesseract works best at ~300 DPI
3. **Denoising** — `cv2.fastNlMeansDenoising` removes Gaussian and salt-and-pepper noise while preserving edges
4. **CLAHE contrast enhancement** — Contrast Limited Adaptive Histogram Equalization improves local contrast in regions with different illumination conditions
5. **Unsharp masking** — sharpens text strokes by subtracting a Gaussian-blurred copy from the image, recovering edge definition lost during scanning or photography
6. **Binarization** — Otsu's automatic thresholding with adaptive fallback: if the foreground ratio is abnormal (>60% or <2%), switches to block-by-block adaptive thresholding
7. **Morphological opening** — removes tiny noise specks that survived binarization using a 2×2 rectangular structuring element
8. **Deskewing** — Hough line transform detects dominant text orientation; the image is rotated to correct skew angles > 0.5°

### Two-Pass OCR Strategy

The system uses a two-pass approach designed for complex scenes (e.g. licence plates in full photos):

1. **Pass 1 (sparse detection)** — Tesseract runs in PSM 11 (sparse text) mode to find WHERE text regions are without assuming layout
2. **Pass 2 (focused re-read)** — the detected text area is cropped, upscaled 3× with Lanczos, and re-read with line-focused modes (PSM 7/6/13/8)
3. The pass with the higher aggregate confidence score is selected as the final result

### Confidence Scoring

Tesseract is run in `image_to_data` mode (TSV output), which provides:
- Recognized word text
- Per-word confidence score (0–100)
- Bounding box coordinates (x, y, width, height)
- Line number and word number

### Confidence Thresholds

| Level  | Score Range | Colour | Interpretation |
|--------|-------------|--------|----------------|
| High   | 80 – 100    | Green  | Reliable — high probability of correct recognition |
| Medium | 50 – 79     | Yellow | Uncertain — review recommended |
| Low    | 0 – 49      | Red    | Unreliable — likely incorrect |

These thresholds are configurable in `backend/pipeline.py`.

---

## 8. Dashboard Walkthrough

1. **Upload** — drag and drop an image or click to browse
2. **Crop (optional)** — drag on the preview to select a region of interest (e.g. just the licence plate); only the selected area will be analyzed
3. **Analyze** — click "Analyze Image" to start processing
4. **Annotated View** — see color-coded bounding boxes on both original and enhanced images
5. **Raw Comparison** — side-by-side view of original vs preprocessed image
6. **Processing Steps** — visual display of the 8-step enhancement pipeline
7. **Confidence Overview** — metric cards showing avg confidence and word counts
8. **Distribution Chart** — bar chart comparing high/medium/low split before and after
9. **Extracted Text** — plate-style display + clean text, with word-level confidence highlights
10. **Word Table** — search any word or filter by confidence level

---

## 9. Configuration

Edit `backend/pipeline.py` to adjust:

```python
CONF_HIGH   = 80   # Minimum score for green (high confidence)
CONF_MEDIUM = 50   # Minimum score for yellow (medium confidence)
```

Edit `backend/app.py` to adjust:

```python
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # max upload size
```

---

## 10. Running Tests

```bash
cd ocr_project
python -m pytest tests/test_pipeline.py -v
```

Expected output:
```
tests/test_pipeline.py::TestConfidenceColor::test_high_confidence_is_green PASSED
tests/test_pipeline.py::TestConfidenceColor::test_medium_confidence_is_yellow PASSED
...
```

---

## 11. Sample Results

Test with any of these types of degraded images:

- Blurry or out-of-focus text photos
- Old scanned newspaper or book pages
- Low-light handwritten notes photographs
- Printed documents with coffee stains or fading
- Photocopies with uneven contrast

---

## 12. Technologies Used

| Component | Technology | Purpose |
|---|---|---|
| Backend | Python 3.9+, Flask 3.0 | Web server and REST API |
| Image processing | OpenCV 4.8 | Preprocessing pipeline |
| OCR engine | Tesseract 5.x + pytesseract | Text recognition |
| Image I/O | Pillow | Image loading and conversion |
| Numerical ops | NumPy | Array processing |
| Frontend | HTML5, CSS3, Vanilla JS | Dashboard UI |
| Testing | pytest | Unit tests |

---

## 13. Limitations & Future Work

**Current limitations:**
- Works best on printed text; handwritten text accuracy is lower
- Tesseract confidence scores can be inconsistent across document types
- Processing time increases with image size (typically 2–5 seconds)

**Possible extensions:**
- Multi-model ensemble (PaddleOCR + EasyOCR + Tesseract voting)
- Domain-specific vocabulary injection (medical, legal)
- Support for multi-language documents
- Batch processing mode for multiple images
- Export confidence report as PDF

---

## 14. Authors

- **[Your Name]** — [Your Roll Number]
- Course: Digital Image Processing
- Institution: [Your College Name]
- Submitted: [Month] [Year]
