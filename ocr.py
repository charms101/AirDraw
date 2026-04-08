"""
ocr.py
------
Wraps pytesseract OCR processing on the AirDraw canvas.

Pipeline
--------
1. Convert canvas to greyscale
2. Resize (upscale) for better OCR accuracy
3. Apply adaptive thresholding (handles uneven ink brightness)
4. Invert if needed (Tesseract prefers dark text on light background)
5. Run pytesseract.image_to_string()
6. Return cleaned text + print to console

This module is intentionally lightweight – OCR is triggered on demand,
not every frame, so it does not need to be optimised for real-time use.
"""

import sys
import time
from typing import Optional

import cv2
import numpy as np


# ── Tesseract availability guard ──────────────────────────────────────────────

try:
    import pytesseract
    _TESSERACT_OK = True
except ImportError:
    _TESSERACT_OK = False
    print(
        "[OCR] pytesseract not installed. "
        "Run: pip install pytesseract  and install Tesseract-OCR binary.",
        file=sys.stderr,
    )


# ── Public API ────────────────────────────────────────────────────────────────

def run_ocr(canvas: np.ndarray, verbose: bool = True) -> str:
    """
    Perform OCR on a drawing canvas and return the recognised text.

    Parameters
    ----------
    canvas  : np.ndarray   BGR canvas image (from DrawingCanvas.snapshot)
    verbose : bool         If True, print results to stdout

    Returns
    -------
    str   Recognised text (empty string on failure or no text found)
    """
    if not _TESSERACT_OK:
        return "[pytesseract not available]"

    if canvas is None or canvas.size == 0:
        return ""

    t0 = time.time()

    # ── 1. Greyscale ──
    gray = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)

    # ── 2. Upscale for accuracy (Tesseract works best ≥ 300 DPI / large chars) ──
    scale  = 2
    h, w   = gray.shape
    gray   = cv2.resize(gray, (w * scale, h * scale), interpolation=cv2.INTER_CUBIC)

    # ── 3. Adaptive threshold ──
    thresh = cv2.adaptiveThreshold(
        gray, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,          # dark background → white text
        blockSize=15,
        C=4,
    )

    # ── 4. Morphological clean-up (remove tiny noise blobs) ──
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel, iterations=1)

    # ── 5. Invert so Tesseract sees black text on white background ──
    thresh_for_tess = cv2.bitwise_not(thresh)

    # ── 6. Run Tesseract ──
    #   Page segmentation mode 6 = "Assume a single uniform block of text"
    #   Works well for freehand writing mixed with single words
    config = r"--oem 3 --psm 6"
    try:
        raw_text = pytesseract.image_to_string(thresh_for_tess, config=config)
    except Exception as exc:
        print(f"[OCR] Tesseract error: {exc}", file=sys.stderr)
        return ""

    # ── 7. Clean up ──
    text = raw_text.strip()

    elapsed = time.time() - t0

    if verbose:
        sep = "─" * 40
        print(f"\n{sep}")
        print(f"[OCR]  ({elapsed*1000:.0f} ms)")
        print(f"Result: {repr(text) if text else '(no text detected)'}")
        print(sep)

    return text


def preprocess_for_debug(canvas: np.ndarray) -> np.ndarray:
    """
    Return the thresholded image that would be sent to Tesseract.
    Useful for displaying in a debug window.
    """
    gray   = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)
    thresh = cv2.adaptiveThreshold(
        gray, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        blockSize=15, C=4,
    )
    return thresh
