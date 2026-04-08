"""
hand_tracker.py
---------------
Handles MediaPipe hand detection and landmark extraction.
Provides normalized (x, y) coordinates for all 21 hand landmarks.
"""

import cv2
import mediapipe as mp
import numpy as np


class HandTracker:
    """
    Wraps MediaPipe Hands for single-hand real-time tracking.

    Attributes
    ----------
    hands       : MediaPipe Hands solution object
    mp_draw     : MediaPipe drawing utilities
    mp_hands    : MediaPipe hands module reference
    results     : Latest detection results
    """

    def __init__(
        self,
        max_hands: int = 1,
        detection_confidence: float = 0.75,
        tracking_confidence: float = 0.75,
    ):
        self.mp_hands = mp.solutions.hands
        self.mp_draw  = mp.solutions.drawing_utils
        self.mp_styles = mp.solutions.drawing_styles

        self.hands = self.mp_hands.Hands(
            max_num_hands=max_hands,
            min_detection_confidence=detection_confidence,
            min_tracking_confidence=tracking_confidence,
        )
        self.results = None

    # ------------------------------------------------------------------
    # Core processing
    # ------------------------------------------------------------------

    def process(self, frame: np.ndarray) -> np.ndarray:
        """
        Run hand detection on a BGR frame.

        Parameters
        ----------
        frame : np.ndarray  BGR image from OpenCV

        Returns
        -------
        frame : np.ndarray  Same frame (unmodified; drawing is opt-in)
        """
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        self.results = self.hands.process(rgb)
        return frame

    def draw_landmarks(self, frame: np.ndarray) -> np.ndarray:
        """
        Overlay skeleton landmarks on *frame* (in-place).
        Only draws when a hand is detected.
        """
        if self.results and self.results.multi_hand_landmarks:
            for hand_lms in self.results.multi_hand_landmarks:
                self.mp_draw.draw_landmarks(
                    frame,
                    hand_lms,
                    self.mp_hands.HAND_CONNECTIONS,
                    self.mp_styles.get_default_hand_landmarks_style(),
                    self.mp_styles.get_default_hand_connections_style(),
                )
        return frame

    # ------------------------------------------------------------------
    # Landmark access helpers
    # ------------------------------------------------------------------

    def get_landmarks(self, frame: np.ndarray, hand_index: int = 0):
        """
        Return pixel-space (x, y) for every landmark of the requested hand.

        Parameters
        ----------
        frame      : np.ndarray  Source frame (used for width / height)
        hand_index : int         Which hand to query (0 = first detected)

        Returns
        -------
        list[(int, int)] | None   21-element list of (x, y) tuples,
                                  or None if no hand is present.
        """
        if not (self.results and self.results.multi_hand_landmarks):
            return None
        if hand_index >= len(self.results.multi_hand_landmarks):
            return None

        h, w = frame.shape[:2]
        hand_lms = self.results.multi_hand_landmarks[hand_index]
        return [
            (int(lm.x * w), int(lm.y * h))
            for lm in hand_lms.landmark
        ]

    def get_index_tip(self, frame: np.ndarray):
        """
        Convenience wrapper – returns pixel (x, y) of index finger tip
        (landmark 8), or None if no hand is detected.
        """
        lms = self.get_landmarks(frame)
        if lms is None:
            return None
        return lms[8]   # index finger tip

    def hand_detected(self) -> bool:
        """Return True if at least one hand is currently tracked."""
        return bool(self.results and self.results.multi_hand_landmarks)

    # ------------------------------------------------------------------
    # Clean up
    # ------------------------------------------------------------------

    def release(self):
        """Close the MediaPipe Hands graph."""
        self.hands.close()
