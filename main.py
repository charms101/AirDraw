"""
main.py
-------
AirDraw – Air-drawing application using hand gestures + webcam.

Usage
-----
    python main.py [--camera INDEX] [--width W] [--height H]

Gestures
--------
    ☝️  Index finger only  → Draw
    ✌️  Index + Middle     → Erase
    ✊  Fist               → End current stroke (lift pen)
    ✋  Open palm          → Clear entire canvas

Keyboard shortcuts
------------------
    Q        Quit
    C        Clear canvas
    O        Toggle OCR overlay
    R        Run OCR now
    E        Toggle erase mode
    [        Decrease brush size
    ]        Increase brush size
    H        Toggle keyboard help
"""

import argparse
import sys
import time
from collections import deque
from typing import Optional, Tuple

import cv2
import numpy as np

# ── Local modules ──────────────────────────────────────────────────────────────
from hand_tracker   import HandTracker
from gesture_utils  import (
    get_finger_states, classify_gesture, is_fist,
    GESTURE_DRAW, GESTURE_ERASE, GESTURE_CLEAR, GESTURE_FIST, GESTURE_IDLE,
)
from drawing_utils  import DrawingCanvas
from ui             import HUD, PALETTE, draw_help_overlay
from ocr            import run_ocr


# ──────────────────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────────────────

class FPSCounter:
    """Rolling-average FPS estimator."""

    def __init__(self, window: int = 30):
        self._times: deque = deque(maxlen=window)

    def tick(self) -> float:
        self._times.append(time.time())
        if len(self._times) < 2:
            return 0.0
        span = self._times[-1] - self._times[0]
        return (len(self._times) - 1) / span if span > 0 else 0.0


class DebouncedAction:
    """Prevent repeated triggering of one-shot actions (e.g., save, clear)."""

    def __init__(self, cooldown: float = 1.5):
        self.cooldown  = cooldown
        self._last_hit = 0.0

    def fire(self) -> bool:
        """Return True (and record timestamp) only if cooldown has passed."""
        now = time.time()
        if now - self._last_hit >= self.cooldown:
            self._last_hit = now
            return True
        return False


# ──────────────────────────────────────────────────────────────────────────────
# Application
# ──────────────────────────────────────────────────────────────────────────────

class AirDrawApp:
    """
    Main application class.
    Owns the webcam capture, all sub-systems, and the event loop.
    """

    def __init__(self, camera_index: int = 0, width: int = 1280, height: int = 720):
        # ── Capture ──
        self.cap = cv2.VideoCapture(camera_index)
        if not self.cap.isOpened():
            sys.exit("[AirDraw] Cannot open camera. "
                     f"Tried index {camera_index}.")

        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH,  width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.cap.set(cv2.CAP_PROP_FPS, 30)

        # Read back actual resolution (may differ from requested)
        self.width  = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        print(f"[AirDraw] Camera: {self.width}×{self.height}")

        # ── Sub-systems ──
        self.tracker = HandTracker(max_hands=1,
                                   detection_confidence=0.75,
                                   tracking_confidence=0.75)
        self.canvas  = DrawingCanvas(width=self.width, height=self.height)
        self.hud     = HUD()
        self.hud.build_layout(self.width, self.height)

        # ── State ──
        self.mode          : str   = GESTURE_DRAW   # current interaction mode
        self.active_color  : Tuple[int,int,int] = (255, 255, 0)  # Cyan default
        self.erase_mode    : bool  = False
        self.show_help     : bool  = False
        self.fps_counter              = FPSCounter()
        self.clear_debounce           = DebouncedAction(cooldown=1.5)
        self.button_debounce          = DebouncedAction(cooldown=0.5)
        self.ocr_debounce             = DebouncedAction(cooldown=3.0)

        # Fist-flash: timestamp of last confirmed fist (for visual cue)
        self._fist_flash_at: float = 0.0
        self._FIST_FLASH_DURATION: float = 0.4   # seconds to show the cue

        # Gesture state (for hysteresis / stability)
        self._gesture_history: deque = deque(maxlen=8)
        self._prev_gesture   : str   = GESTURE_IDLE

        # Last known fingertip position (for UI hit-testing)
        self._last_tip: Optional[Tuple[int,int]] = None

    # ── Gesture stability ─────────────────────────────────────────────────────

    def _stable_gesture(self, raw: str) -> str:
        """
        Return a gesture only when it has dominated the recent history.
        This prevents accidental one-frame triggers.
        """
        self._gesture_history.append(raw)
        if self._gesture_history.count(raw) >= 5:
            return raw
        return self._prev_gesture

    # ── Action handlers ───────────────────────────────────────────────────────

    def _do_clear(self):
        if self.clear_debounce.fire():
            self.canvas.clear()
            self.hud.show_toast("Canvas cleared", color=(60,60,220))

    def _do_ocr(self):
        if self.ocr_debounce.fire():
            text = run_ocr(self.canvas.snapshot)
            self.hud.ocr_text = text if text else "(nothing recognised)"
            self.hud.show_toast("OCR complete", color=(200,140,0))
            self.hud.show_ocr_overlay = True

    # ── Main loop ─────────────────────────────────────────────────────────────

    def run(self):
        print("[AirDraw] Running – press H for keyboard help, Q to quit.")
        cv2.namedWindow("AirDraw", cv2.WINDOW_NORMAL)

        while True:
            # ── 1. Capture frame ──
            ok, frame = self.cap.read()
            if not ok:
                print("[AirDraw] Frame capture failed. Retrying…")
                continue

            # ── 2. Flip (mirror / selfie view) ──
            frame = cv2.flip(frame, 1)

            # ── 3. Hand tracking ──
            self.tracker.process(frame)
            landmarks  = self.tracker.get_landmarks(frame)
            tip_raw    = self.tracker.get_index_tip(frame)  # None if no hand

            # ── 4. Finger states + gesture ──
            if landmarks:
                finger_states = get_finger_states(landmarks)
                raw_gesture   = classify_gesture(finger_states)
            else:
                finger_states = [0,0,0,0,0]
                raw_gesture   = GESTURE_IDLE

            gesture = self._stable_gesture(raw_gesture)

            # ── 5. UI button interaction (finger in top bar) ──
            if tip_raw is not None and tip_raw[1] <= 70:
                # Finger is in the HUD bar area – check button hits
                hit = self.hud.hit_test_button(tip_raw)
                if hit and self.button_debounce.fire():
                    if hit in PALETTE:
                        self.active_color = PALETTE[hit]
                        self.canvas.set_color(self.active_color)
                        self.erase_mode = False
                        self.hud.show_toast(f"Color: {hit}", color=PALETTE[hit])
                    elif hit == "CLEAR":
                        self._do_clear()
                    elif hit == "OCR":
                        self._do_ocr()
                # Don't draw while finger is in UI bar
                self.canvas.lift_pen()

            # ── 6. Gesture-based colour selection (top region, outside buttons) ──
            elif tip_raw is not None and tip_raw[1] < 100:
                color_hit = self.hud.get_color_from_position(*tip_raw)
                if color_hit and gesture == GESTURE_DRAW:
                    if self.button_debounce.fire():
                        self.active_color = color_hit
                        self.canvas.set_color(self.active_color)
                self.canvas.lift_pen()

            # ── 7. Gesture → action ──
            else:
                if gesture == GESTURE_CLEAR:
                    self._do_clear()
                    self.canvas.lift_pen()

                elif gesture == GESTURE_FIST:
                    # Fist ends the current stroke without clearing the canvas.
                    # Record timestamp so the visual flash cue can be rendered.
                    self.canvas.lift_pen()
                    if is_fist(landmarks):   # confirm with robust dual-signal check
                        self._fist_flash_at = time.time()

                elif gesture == GESTURE_ERASE:
                    if tip_raw:
                        self.canvas.draw(tip_raw, erase=True)
                    else:
                        self.canvas.lift_pen()

                elif gesture == GESTURE_DRAW:
                    if tip_raw:
                        self.canvas.draw(tip_raw, erase=False)
                    else:
                        self.canvas.lift_pen()

                else:   # IDLE – lift pen
                    self.canvas.lift_pen()

            # ── Update mode for HUD ──
            if gesture == GESTURE_ERASE or self.erase_mode:
                self.mode = "ERASE"
            elif gesture == GESTURE_FIST:
                self.mode = "FIST"
            elif gesture == GESTURE_DRAW:
                self.mode = "DRAW"
            else:
                self.mode = "IDLE"

            self._prev_gesture = gesture

            # ── 8. Overlay canvas onto frame ──
            composited = self.canvas.overlay_on_frame(frame)

            # ── 9. Draw skeleton ──
            self.tracker.draw_landmarks(composited)

            # ── 10. Render HUD ──
            fps = self.fps_counter.tick()
            composited = self.hud.render(
                composited,
                active_color=self.active_color,
                mode=self.mode,
                fps=fps,
                gesture=gesture,
            )

            # ── 11. Fingertip cursor ──
            if tip_raw is not None:
                color_dot = (0, 0, 200) if self.mode == "ERASE" else self.active_color
                cv2.circle(composited, tip_raw, 8, color_dot, 2, cv2.LINE_AA)
                cv2.circle(composited, tip_raw, 2, (255,255,255), -1, cv2.LINE_AA)

            # ── 11b. Fist flash visual cue ──
            # For _FIST_FLASH_DURATION seconds after a fist, draw an expanding
            # red ring around the palm centre so the user gets clear feedback
            # that the stroke was ended.
            fist_age = time.time() - self._fist_flash_at
            if fist_age < self._FIST_FLASH_DURATION and landmarks:
                # Normalise 0→1 over the flash window (1 = just fired, 0 = expired)
                t_norm  = 1.0 - (fist_age / self._FIST_FLASH_DURATION)
                # Palm centre = landmark 9 (middle-finger MCP)
                px, py  = landmarks[9]
                # Ring expands outward as it fades
                radius  = int(24 + 26 * (1.0 - t_norm))
                opacity = int(220 * t_norm)
                ring_color = (opacity // 4, opacity // 4, opacity)   # red-ish BGR
                cv2.circle(composited, (px, py), radius, ring_color, 3, cv2.LINE_AA)
                # Small label above the ring
                label_y = py - radius - 8
                if label_y > 10:
                    cv2.putText(
                        composited, "stroke ended",
                        (px - 45, label_y),
                        cv2.FONT_HERSHEY_DUPLEX, 0.45,
                        (160, 160, 255), 1, cv2.LINE_AA,
                    )

            # ── 12. Help overlay ──
            if self.show_help:
                composited = draw_help_overlay(composited)

            # ── 13. Display ──
            cv2.imshow("AirDraw", composited)

            # ── 14. Keyboard handling ──
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q') or key == 27:      # Q or ESC
                break
            elif key == ord('c'):
                self._do_clear()
            elif key == ord('o'):
                self.hud.show_ocr_overlay = not self.hud.show_ocr_overlay
                state = "ON" if self.hud.show_ocr_overlay else "OFF"
                self.hud.show_toast(f"OCR overlay {state}")
            elif key == ord('r'):
                self._do_ocr()
            elif key == ord('e'):
                self.erase_mode = not self.erase_mode
                self.hud.show_toast(
                    "Erase ON" if self.erase_mode else "Erase OFF"
                )
            elif key == ord('['):
                t = max(1, self.canvas.brush_thickness - 1)
                self.canvas.set_brush_thickness(t)
                self.hud.show_toast(f"Brush: {t}px")
            elif key == ord(']'):
                t = min(30, self.canvas.brush_thickness + 1)
                self.canvas.set_brush_thickness(t)
                self.hud.show_toast(f"Brush: {t}px")
            elif key == ord('h'):
                self.show_help = not self.show_help

        # ── Clean up ──
        self.tracker.release()
        self.cap.release()
        cv2.destroyAllWindows()
        print("[AirDraw] Goodbye!")


# ──────────────────────────────────────────────────────────────────────────────
# Entry point
# ──────────────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description="AirDraw – gesture-based air drawing")
    p.add_argument("--camera", type=int, default=0,
                   help="Camera device index (default: 0)")
    p.add_argument("--width",  type=int, default=1280,
                   help="Requested capture width  (default: 1280)")
    p.add_argument("--height", type=int, default=720,
                   help="Requested capture height (default: 720)")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    app  = AirDrawApp(
        camera_index=args.camera,
        width=args.width,
        height=args.height,
    )
    app.run()
