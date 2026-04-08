"""
drawing_utils.py
----------------
Manages the drawing canvas and all rendering operations.

Features
--------
* Separate black canvas composited onto the webcam feed
* Exponential moving-average smoothing for stable strokes
* Erase mode (black circles)
* Clear canvas
* Save canvas to timestamped PNG
"""

import os
import time
from datetime import datetime
from typing import Optional, Tuple

import cv2
import numpy as np


# ── Smoothing ────────────────────────────────────────────────────────────────

class PositionSmoother:
    """
    Exponential moving-average smoother for (x, y) finger positions.

    Formula
    -------
        smoothed = alpha * prev + (1 - alpha) * current

    A higher alpha gives more inertia (smoother but laggier).
    """

    def __init__(self, alpha: float = 0.65):
        self.alpha = alpha
        self._prev: Optional[Tuple[float, float]] = None

    def smooth(self, current: Tuple[int, int]) -> Tuple[int, int]:
        """
        Apply EMA and return smoothed integer coordinates.

        Parameters
        ----------
        current : (int, int)  Raw position from hand tracker

        Returns
        -------
        (int, int)  Smoothed position
        """
        cx, cy = current
        if self._prev is None:
            self._prev = (float(cx), float(cy))
            return current

        px, py = self._prev
        sx = self.alpha * px + (1.0 - self.alpha) * cx
        sy = self.alpha * py + (1.0 - self.alpha) * cy
        self._prev = (sx, sy)
        return (int(sx), int(sy))

    def reset(self):
        """Forget previous position (call when finger lifts off)."""
        self._prev = None


# ── Canvas manager ───────────────────────────────────────────────────────────

class DrawingCanvas:
    """
    Maintains a persistent black canvas and handles all draw/erase operations.

    Parameters
    ----------
    width, height   : Canvas dimensions (should match webcam resolution)
    eraser_radius   : Radius of the erase brush in pixels
    save_directory  : Where to write saved PNG files
    """

    def __init__(
        self,
        width: int = 640,
        height: int = 480,
        eraser_radius: int = 25,
        save_directory: str = "saved_drawings",
    ):
        self.width  = width
        self.height = height
        self.eraser_radius = eraser_radius
        self.save_directory = save_directory

        # Primary canvas – black background, colour strokes drawn here
        self.canvas: np.ndarray = np.zeros((height, width, 3), dtype=np.uint8)

        # Smoother and stroke state
        self.smoother    = PositionSmoother(alpha=0.65)
        self.prev_point: Optional[Tuple[int, int]] = None

        # Current drawing colour
        self.color: Tuple[int, int, int] = (0, 255, 255)   # cyan default
        self.brush_thickness: int = 4

        os.makedirs(save_directory, exist_ok=True)

    # ── Drawing ──────────────────────────────────────────────────────────────

    def draw(self, current_raw: Tuple[int, int], erase: bool = False):
        """
        Draw a stroke from the previous smoothed point to the current point.

        Parameters
        ----------
        current_raw : (int, int)  Raw index-finger-tip pixel position
        erase       : bool        True → erase mode (black circle)
        """
        smoothed = self.smoother.smooth(current_raw)

        if erase:
            cv2.circle(self.canvas, smoothed, self.eraser_radius, (0, 0, 0), -1)
            self.prev_point = None          # don't connect erase strokes
            return

        if self.prev_point is not None:
            cv2.line(
                self.canvas,
                self.prev_point,
                smoothed,
                self.color,
                self.brush_thickness,
                lineType=cv2.LINE_AA,
            )

        self.prev_point = smoothed

    def lift_pen(self):
        """Call when the user stops drawing (finger lifted or gesture changed)."""
        self.prev_point = None
        self.smoother.reset()

    # ── Canvas operations ────────────────────────────────────────────────────

    def clear(self):
        """Reset the entire canvas to black."""
        self.canvas[:] = 0
        self.lift_pen()

    def overlay_on_frame(self, frame: np.ndarray) -> np.ndarray:
        """
        Alpha-composite the canvas onto *frame*.

        Non-black pixels on the canvas are blended over the webcam image
        so drawings appear translucent-to-opaque on top of the live feed.

        Returns
        -------
        np.ndarray  Composited BGR frame
        """
        # Mask: wherever the canvas has any colour, let it show
        gray   = cv2.cvtColor(self.canvas, cv2.COLOR_BGR2GRAY)
        _, mask = cv2.threshold(gray, 10, 255, cv2.THRESH_BINARY)
        mask_inv = cv2.bitwise_not(mask)

        # Background: frame with drawing region zeroed out
        bg = cv2.bitwise_and(frame, frame, mask=mask_inv)
        # Foreground: canvas pixels (where drawn)
        fg = cv2.bitwise_and(self.canvas, self.canvas, mask=mask)

        return cv2.add(bg, fg)

    # ── Colour / brush ───────────────────────────────────────────────────────

    def set_color(self, color: Tuple[int, int, int]):
        """Set the active drawing colour (BGR)."""
        self.color = color

    def set_brush_thickness(self, thickness: int):
        """Set line thickness in pixels."""
        self.brush_thickness = max(1, thickness)

    # ── Save ─────────────────────────────────────────────────────────────────

    def save(self) -> str:
        """
        Save the current canvas as a PNG.

        Returns
        -------
        str  Path to the saved file.
        """
        ts       = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = os.path.join(self.save_directory, f"airdraw_{ts}.png")
        cv2.imwrite(filename, self.canvas)
        print(f"[AirDraw] Canvas saved → {filename}")
        return filename

    # ── Accessors ─────────────────────────────────────────────────────────────

    @property
    def snapshot(self) -> np.ndarray:
        """Return a copy of the current canvas (for OCR or external use)."""
        return self.canvas.copy()
