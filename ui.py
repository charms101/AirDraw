"""
ui.py
-----
Renders all HUD elements onto the live frame:
  • Colour palette buttons (top bar)
  • Clear / Save shortcut buttons
  • Mode indicator (DRAW / ERASE)
  • FPS counter
  • Gesture hint strip
  • OCR result overlay
  • Notification toasts
"""

import time
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np


# ── Palette definition ────────────────────────────────────────────────────────

# Each entry: display_name → BGR colour
PALETTE: Dict[str, Tuple[int, int, int]] = {
    "Cyan"   : (255, 255,   0),
    "Green"  : (  0, 220,   0),
    "Red"    : (  0,   0, 220),
    "Yellow" : (  0, 220, 220),
    "White"  : (255, 255, 255),
    "Magenta": (220,   0, 220),
    "Orange" : (  0, 140, 255),
    "Blue"   : (220,   0,   0),
}

# ── Layout constants ──────────────────────────────────────────────────────────

BAR_HEIGHT      = 70        # Height of the top button strip
BUTTON_MARGIN   = 6         # Gap between buttons
FONT            = cv2.FONT_HERSHEY_DUPLEX
FONT_SCALE_SM   = 0.45
FONT_SCALE_MD   = 0.60
FONT_THICKNESS  = 1


# ── Toast ─────────────────────────────────────────────────────────────────────

class Toast:
    """Short-lived on-screen notification."""

    def __init__(self, message: str, duration: float = 2.0,
                 color: Tuple[int,int,int] = (50, 220, 50)):
        self.message  = message
        self.duration = duration
        self.color    = color
        self._born    = time.time()

    @property
    def alive(self) -> bool:
        return (time.time() - self._born) < self.duration


# ── HUD renderer ──────────────────────────────────────────────────────────────

class HUD:
    """
    Stateful HUD – call build_layout() once after you know the frame size,
    then call render() every frame.
    """

    def __init__(self):
        self.width        : int  = 640
        self.height       : int  = 480
        self.palette_rects: Dict[str, Tuple[int,int,int,int]] = {}
        self.clear_rect   : Tuple[int,int,int,int] = (0,0,0,0)
        self.save_rect    : Tuple[int,int,int,int] = (0,0,0,0)
        self.ocr_rect     : Tuple[int,int,int,int] = (0,0,0,0)
        self._toasts      : List[Toast] = []
        self.ocr_text     : str  = ""
        self.show_ocr_overlay: bool = False

    # ── One-time layout ───────────────────────────────────────────────────────

    def build_layout(self, width: int, height: int):
        """Compute button positions based on frame size."""
        self.width  = width
        self.height = height

        # ---------- Palette buttons (left portion of top bar) ----------
        n_colors    = len(PALETTE)
        # Reserve 160 px on the right for Clear / Save / OCR buttons
        palette_w   = width - 165
        btn_w       = (palette_w - BUTTON_MARGIN * (n_colors + 1)) // n_colors

        x = BUTTON_MARGIN
        for name in PALETTE:
            self.palette_rects[name] = (
                x, BUTTON_MARGIN,
                x + btn_w, BAR_HEIGHT - BUTTON_MARGIN,
            )
            x += btn_w + BUTTON_MARGIN

        # ---------- Action buttons (right side) ----------
        btn_h   = BAR_HEIGHT - 2 * BUTTON_MARGIN
        bx_base = width - 155
        bw      = 45

        self.clear_rect = (bx_base,      BUTTON_MARGIN, bx_base + bw,      BAR_HEIGHT - BUTTON_MARGIN)
        self.save_rect  = (bx_base + 52, BUTTON_MARGIN, bx_base + bw + 52, BAR_HEIGHT - BUTTON_MARGIN)
        self.ocr_rect   = (bx_base + 104,BUTTON_MARGIN, bx_base + bw + 104,BAR_HEIGHT - BUTTON_MARGIN)

    # ── Layout query helpers ──────────────────────────────────────────────────

    def get_color_from_position(
        self, x: int, y: int
    ) -> Optional[Tuple[int,int,int]]:
        """
        If (x, y) is inside a palette button, return its BGR colour.
        Returns None if position is outside all buttons.
        """
        if y > BAR_HEIGHT:
            return None
        for name, (x1, y1, x2, y2) in self.palette_rects.items():
            if x1 <= x <= x2 and y1 <= y <= y2:
                return PALETTE[name]
        return None

    def is_clear_hit(self, x: int, y: int) -> bool:
        x1, y1, x2, y2 = self.clear_rect
        return x1 <= x <= x2 and y1 <= y <= y2

    def is_save_hit(self, x: int, y: int) -> bool:
        x1, y1, x2, y2 = self.save_rect
        return x1 <= x <= x2 and y1 <= y <= y2

    def is_ocr_hit(self, x: int, y: int) -> bool:
        x1, y1, x2, y2 = self.ocr_rect
        return x1 <= x <= x2 and y1 <= y <= y2

    def hit_test_button(
        self, fingertip: Tuple[int, int]
    ) -> Optional[str]:
        """
        Test whether the index fingertip hovers over any button.

        Returns
        -------
        "CLEAR" | "SAVE" | "OCR" | colour_name | None
        """
        x, y = fingertip
        if y > BAR_HEIGHT:
            return None

        for name, (x1, y1, x2, y2) in self.palette_rects.items():
            if x1 <= x <= x2:
                return name   # colour name

        if self.is_clear_hit(x, y):
            return "CLEAR"
        if self.is_save_hit(x, y):
            return "SAVE"
        if self.is_ocr_hit(x, y):
            return "OCR"
        return None

    # ── Toasts ────────────────────────────────────────────────────────────────

    def show_toast(
        self,
        message: str,
        duration: float = 2.0,
        color: Tuple[int,int,int] = (50, 220, 50),
    ):
        self._toasts = [t for t in self._toasts if t.alive]   # purge expired
        self._toasts.append(Toast(message, duration, color))

    # ── Main render ───────────────────────────────────────────────────────────

    def render(
        self,
        frame: np.ndarray,
        active_color: Tuple[int,int,int],
        mode: str,          # "DRAW" or "ERASE"
        fps: float,
        gesture: str,
    ) -> np.ndarray:
        """
        Draw the entire HUD onto *frame* and return the result.
        All drawing is done on a copy to avoid mutating the caller's array.
        """
        out = frame.copy()

        # ── Semi-transparent top bar backdrop ──
        overlay = out.copy()
        cv2.rectangle(overlay, (0, 0), (self.width, BAR_HEIGHT), (20, 20, 20), -1)
        cv2.addWeighted(overlay, 0.65, out, 0.35, 0, out)

        # ── Palette buttons ──
        for name, (x1, y1, x2, y2) in self.palette_rects.items():
            bgr = PALETTE[name]
            is_active = (bgr == active_color)
            cv2.rectangle(out, (x1, y1), (x2, y2), bgr, -1)
            # Border: thick white if active
            border_color = (255, 255, 255) if is_active else (80, 80, 80)
            border_thick = 3 if is_active else 1
            cv2.rectangle(out, (x1, y1), (x2, y2), border_color, border_thick)

            # Label (short – first char)
            text_color = (0,0,0) if sum(bgr) > 400 else (220, 220, 220)
            cx = (x1 + x2) // 2
            cy = (y1 + y2) // 2 + 5
            cv2.putText(out, name[0], (cx - 5, cy), FONT,
                        FONT_SCALE_SM, text_color, FONT_THICKNESS, cv2.LINE_AA)

        # ── Action buttons ──
        for label, rect, bg in [
            ("CLR", self.clear_rect, (0,  60, 200)),
            ("SAV", self.save_rect,  (0, 160,  60)),
            ("OCR", self.ocr_rect,   (160, 60,   0)),
        ]:
            x1, y1, x2, y2 = rect
            cv2.rectangle(out, (x1, y1), (x2, y2), bg, -1)
            cv2.rectangle(out, (x1, y1), (x2, y2), (180,180,180), 1)
            tw, th = cv2.getTextSize(label, FONT, FONT_SCALE_SM, FONT_THICKNESS)[0]
            tx = x1 + ((x2 - x1) - tw) // 2
            ty = y1 + ((y2 - y1) + th) // 2
            cv2.putText(out, label, (tx, ty), FONT,
                        FONT_SCALE_SM, (230,230,230), FONT_THICKNESS, cv2.LINE_AA)

        # ── Mode pill (bottom-left) ──
        mode_color = (60, 200, 60) if mode == "DRAW" else (60, 60, 220)
        pill_x, pill_y = 12, self.height - 45
        cv2.rectangle(out, (pill_x, pill_y), (pill_x + 110, pill_y + 28),
                      mode_color, -1)
        cv2.rectangle(out, (pill_x, pill_y), (pill_x + 110, pill_y + 28),
                      (200,200,200), 1)
        cv2.putText(out, f"MODE: {mode}", (pill_x + 5, pill_y + 19),
                    FONT, FONT_SCALE_SM, (10,10,10), FONT_THICKNESS, cv2.LINE_AA)

        # ── Active colour swatch ──
        sw_x = pill_x + 120
        cv2.rectangle(out, (sw_x, pill_y), (sw_x + 28, pill_y + 28),
                      active_color, -1)
        cv2.rectangle(out, (sw_x, pill_y), (sw_x + 28, pill_y + 28),
                      (200,200,200), 1)

        # ── Gesture label ──
        g_text = f"Gesture: {gesture}"
        cv2.putText(out, g_text,
                    (sw_x + 36, pill_y + 19),
                    FONT, FONT_SCALE_SM, (200,200,200), FONT_THICKNESS, cv2.LINE_AA)

        # ── FPS (top-right) ──
        fps_text = f"FPS:{fps:.0f}"
        (fw, _), _ = cv2.getTextSize(fps_text, FONT, FONT_SCALE_SM, FONT_THICKNESS)
        cv2.putText(out, fps_text,
                    (self.width - fw - 6, BAR_HEIGHT + 18),
                    FONT, FONT_SCALE_SM, (180,180,60), FONT_THICKNESS, cv2.LINE_AA)

        # ── Separator line below top bar ──
        cv2.line(out, (0, BAR_HEIGHT), (self.width, BAR_HEIGHT), (80,80,80), 1)

        # ── OCR overlay ──
        if self.show_ocr_overlay and self.ocr_text.strip():
            self._draw_ocr_overlay(out)

        # ── Toasts ──
        self._toasts = [t for t in self._toasts if t.alive]
        for idx, toast in enumerate(reversed(self._toasts)):
            self._draw_toast(out, toast, idx)

        return out

    # ── Private helpers ───────────────────────────────────────────────────────

    def _draw_ocr_overlay(self, frame: np.ndarray):
        """Render OCR result as a semi-transparent panel at bottom of frame."""
        lines = self.ocr_text.strip().split("\n")
        lines = [l for l in lines if l.strip()]
        if not lines:
            return

        line_h = 22
        panel_h = len(lines) * line_h + 14
        panel_y = self.height - panel_h - 50
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, panel_y),
                      (self.width, panel_y + panel_h), (10, 10, 10), -1)
        cv2.addWeighted(overlay, 0.70, frame, 0.30, 0, frame)
        cv2.putText(frame, "OCR:", (8, panel_y + 15),
                    FONT, FONT_SCALE_SM, (0, 200, 200), 1, cv2.LINE_AA)
        for i, line in enumerate(lines):
            cv2.putText(frame, line,
                        (8, panel_y + 15 + (i + 1) * line_h),
                        FONT, FONT_SCALE_MD, (220,220,220), 1, cv2.LINE_AA)

    def _draw_toast(self, frame: np.ndarray, toast: Toast, index: int):
        """Render a single toast notification."""
        elapsed  = time.time() - toast._born
        alpha    = min(1.0, toast.duration - elapsed) / min(0.3, toast.duration)
        alpha    = max(0.0, min(1.0, alpha))

        text     = toast.message
        (tw, th), _ = cv2.getTextSize(text, FONT, FONT_SCALE_MD, FONT_THICKNESS)
        margin   = 10
        bx1      = self.width // 2 - tw // 2 - margin
        by1      = BAR_HEIGHT + 10 + index * (th + 20)
        bx2      = self.width // 2 + tw // 2 + margin
        by2      = by1 + th + margin * 2

        overlay  = frame.copy()
        cv2.rectangle(overlay, (bx1, by1), (bx2, by2), (20,20,20), -1)
        cv2.rectangle(overlay, (bx1, by1), (bx2, by2), toast.color, 2)
        cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)
        cv2.putText(frame, text,
                    (bx1 + margin, by1 + th + margin // 2),
                    FONT, FONT_SCALE_MD, toast.color, FONT_THICKNESS, cv2.LINE_AA)


# ── Keyboard help overlay ─────────────────────────────────────────────────────

KEYBOARD_HELP = [
    ("Q",     "Quit"),
    ("C",     "Clear canvas"),
    ("S",     "Save canvas"),
    ("O",     "Toggle OCR"),
    ("R",     "Run OCR now"),
    ("E",     "Toggle Erase"),
    ("[/]",   "Decrease / Increase brush"),
    ("H",     "Toggle this help"),
]

def draw_help_overlay(frame: np.ndarray) -> np.ndarray:
    """Render a keyboard shortcut reference in the centre of the frame."""
    out     = frame.copy()
    overlay = out.copy()
    w, h    = frame.shape[1], frame.shape[0]
    box_w, box_h = 280, len(KEYBOARD_HELP) * 22 + 40
    bx = (w - box_w) // 2
    by = (h - box_h) // 2
    cv2.rectangle(overlay, (bx, by), (bx + box_w, by + box_h), (15,15,15), -1)
    cv2.addWeighted(overlay, 0.80, out, 0.20, 0, out)
    cv2.rectangle(out, (bx, by), (bx + box_w, by + box_h), (100,100,100), 1)
    cv2.putText(out, "KEYBOARD SHORTCUTS",
                (bx + 20, by + 22), FONT, FONT_SCALE_MD, (0,200,200), 1, cv2.LINE_AA)
    for i, (key, desc) in enumerate(KEYBOARD_HELP):
        y = by + 44 + i * 22
        cv2.putText(out, f"{key:<7} {desc}",
                    (bx + 16, y), FONT, FONT_SCALE_SM, (210,210,210), 1, cv2.LINE_AA)
    return out
