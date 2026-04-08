"""
app.py
------
Flask web server for the Confidence-Aware OCR Dashboard.
Exposes REST endpoints consumed by the frontend.

Endpoints:
    GET  /            → Serve dashboard HTML
    POST /process     → Upload image, run pipeline, return JSON results
    GET  /health      → Health check

Author: [Your Name]
Project: Confidence-Aware OCR with Visual Error Highlighting
"""

import os
import io
import json
from flask import Flask, request, jsonify, render_template, send_from_directory
from werkzeug.utils import secure_filename
from PIL import Image
import numpy as np

from pipeline import run_full_pipeline

app = Flask(
    __name__,
    template_folder='../frontend/templates',
    static_folder='../frontend/static'
)

app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16 MB max upload
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'bmp', 'tiff', 'tif', 'webp'}


def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/health')
def health():
    return jsonify({'status': 'ok', 'message': 'OCR server is running'})


@app.route('/process', methods=['POST'])
def process_image():
    """
    Accept an uploaded image and return full OCR pipeline results.

    Request:  multipart/form-data with field 'image'
    Response: JSON with base64 images, word data, and stats
    """
    if 'image' not in request.files:
        return jsonify({'error': 'No image field in request'}), 400

    file = request.files['image']

    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400

    if not allowed_file(file.filename):
        return jsonify({
            'error': f'File type not supported. Allowed: {", ".join(ALLOWED_EXTENSIONS)}'
        }), 400

    try:
        # Read image from upload stream
        img_bytes = file.read()
        pil_image = Image.open(io.BytesIO(img_bytes)).convert('RGB')

        # Run full pipeline
        results = run_full_pipeline(pil_image)

        return jsonify({
            'success': True,
            'filename': secure_filename(file.filename),
            **results
        })

    except Exception as e:
        return jsonify({'error': f'Processing failed: {str(e)}'}), 500


@app.errorhandler(413)
def too_large(e):
    return jsonify({'error': 'File too large. Maximum size is 16 MB.'}), 413


if __name__ == '__main__':
    print("=" * 55)
    print("  Confidence-Aware OCR Dashboard")
    print("  http://localhost:5000")
    print("=" * 55)
    app.run(debug=True, host='0.0.0.0', port=5000)
