"""
gesture_utils.py
----------------
Determines which fingers are extended and maps landmark patterns to
named application gestures.

Finger indices (MediaPipe 21-point model)
-----------------------------------------
Thumb tip : 4    | Thumb MCP : 2
Index tip : 8    | Index MCP : 5 (pip=6, dip=7)
Middle tip: 12   | Middle MCP: 9
Ring tip  : 16   | Ring MCP  : 13
Pinky tip : 20   | Pinky MCP : 17

Gesture map
-----------
[thumb, index, middle, ring, pinky]
[0, 1, 0, 0, 0]  → DRAW      (index only)
[0, 1, 1, 0, 0]  → ERASE     (index + middle)
[1, 1, 1, 1, 1]  → CLEAR     (open palm)
[0, 0, 0, 0, 0]  → FIST      (ends current stroke)
anything else    → IDLE
"""

import math
from typing import List, Optional, Tuple

# ── Landmark index constants ────────────────────────────────────────────────

THUMB_TIP   = 4;  THUMB_IP    = 3;  THUMB_MCP   = 2
INDEX_TIP   = 8;  INDEX_PIP   = 6
MIDDLE_TIP  = 12; MIDDLE_PIP  = 10
RING_TIP    = 16; RING_PIP    = 14
PINKY_TIP   = 20; PINKY_PIP   = 18

# Palm center used for fist distance check (middle-finger MCP)
PALM_CENTER = 9

# Named gestures (string constants for clarity across modules)
GESTURE_DRAW  = "DRAW"
GESTURE_ERASE = "ERASE"
GESTURE_CLEAR = "CLEAR"
GESTURE_FIST  = "FIST"
GESTURE_IDLE  = "IDLE"


# ── Public helpers ──────────────────────────────────────────────────────────

def get_finger_states(landmarks: List[Tuple[int, int]]) -> List[int]:
    """
    Return a 5-element list: [thumb, index, middle, ring, pinky]
    1 = extended / up,  0 = folded / down.

    Parameters
    ----------
    landmarks : list[(int, int)]   21 pixel-space (x, y) landmarks from
                                   HandTracker.get_landmarks()

    Returns
    -------
    list[int]  Binary finger-state vector.
    """
    if landmarks is None or len(landmarks) < 21:
        return [0, 0, 0, 0, 0]

    states = [0, 0, 0, 0, 0]

    # ── Thumb  (compare x-axis; left hand mirrors, use x distance)
    # Tip to the LEFT of IP joint means extended for a right hand
    # (works reasonably for mirrored/selfie view)
    thumb_extended = abs(landmarks[THUMB_TIP][0] - landmarks[THUMB_MCP][0]) > \
                     abs(landmarks[THUMB_IP][0]  - landmarks[THUMB_MCP][0])
    states[0] = 1 if thumb_extended else 0

    # ── Index
    states[1] = 1 if landmarks[INDEX_TIP][1]  < landmarks[INDEX_PIP][1]  else 0
    # ── Middle
    states[2] = 1 if landmarks[MIDDLE_TIP][1] < landmarks[MIDDLE_PIP][1] else 0
    # ── Ring
    states[3] = 1 if landmarks[RING_TIP][1]   < landmarks[RING_PIP][1]   else 0
    # ── Pinky
    states[4] = 1 if landmarks[PINKY_TIP][1]  < landmarks[PINKY_PIP][1]  else 0

    return states


def classify_gesture(finger_states: List[int]) -> str:
    """
    Map a finger-state vector to a named gesture string.

    Parameters
    ----------
    finger_states : list[int]  Output of get_finger_states()

    Returns
    -------
    str  One of GESTURE_* constants.
    """
    t, i, m, r, p = finger_states

    if [t, i, m, r, p] == [1, 1, 1, 1, 1]:
        return GESTURE_CLEAR          # open palm  ✋

    if [i, m, r, p] == [1, 1, 0, 0]:
        return GESTURE_ERASE          # peace / scissors ✌️

    if [i, m, r, p] == [1, 0, 0, 0]:
        return GESTURE_DRAW           # pointing  ☝️

    if [t, i, m, r, p] == [0, 0, 0, 0, 0]:
        return GESTURE_FIST           # fist — ends stroke ✊

    return GESTURE_IDLE


def is_fist(landmarks: List[Tuple[int, int]]) -> bool:
    """
    Robust fist detection using TWO independent signals that must both agree:

    1. Finger-state vector: all 5 fingers report folded  → [0,0,0,0,0]
    2. Proximity check: all 4 non-thumb fingertips are within
       ``threshold_ratio * hand_span`` of the palm centre (landmark 9).
       This rejects false positives from partially-visible or sideways hands.

    Parameters
    ----------
    landmarks : list[(int, int)]   21 pixel-space landmarks, or None.

    Returns
    -------
    bool   True only when both signals confirm a fist.
    """
    if landmarks is None or len(landmarks) < 21:
        return False

    # Signal 1 — finger states
    states = get_finger_states(landmarks)
    if states != [0, 0, 0, 0, 0]:
        return False

    # Signal 2 — distance: fingertips close to palm centre
    palm   = landmarks[PALM_CENTER]
    # Use wrist→middle-MCP span as the normalisation reference
    wrist  = landmarks[0]
    hand_span = math.hypot(palm[0] - wrist[0], palm[1] - wrist[1])
    if hand_span < 1:        # degenerate frame
        return False

    threshold = hand_span * 0.90   # tips must be within 90 % of hand span
    fingertips = [INDEX_TIP, MIDDLE_TIP, RING_TIP, PINKY_TIP]
    for tip_idx in fingertips:
        tip = landmarks[tip_idx]
        dist = math.hypot(tip[0] - palm[0], tip[1] - palm[1])
        if dist > threshold:
            return False            # a finger is still too extended

    return True


def is_fingertip_in_region(
    tip_xy: Tuple[int, int],
    region: Tuple[int, int, int, int],
) -> bool:
    """
    Check if a fingertip pixel coordinate lies within a rectangle.

    Parameters
    ----------
    tip_xy : (int, int)          Pixel (x, y) of the fingertip.
    region : (x1, y1, x2, y2)   Axis-aligned bounding rectangle.

    Returns
    -------
    bool
    """
    x, y = tip_xy
    x1, y1, x2, y2 = region
    return x1 <= x <= x2 and y1 <= y <= y2
