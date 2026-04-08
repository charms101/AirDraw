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
[1, 0, 0, 0, 0]  → SAVE      (thumbs-up)
anything else    → IDLE
"""

from typing import List, Optional, Tuple

# ── Landmark index constants ────────────────────────────────────────────────

THUMB_TIP   = 4;  THUMB_IP    = 3;  THUMB_MCP   = 2
INDEX_TIP   = 8;  INDEX_PIP   = 6
MIDDLE_TIP  = 12; MIDDLE_PIP  = 10
RING_TIP    = 16; RING_PIP    = 14
PINKY_TIP   = 20; PINKY_PIP   = 18

# Named gestures (string constants for clarity across modules)
GESTURE_DRAW  = "DRAW"
GESTURE_ERASE = "ERASE"
GESTURE_CLEAR = "CLEAR"
GESTURE_SAVE  = "SAVE"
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

    if [t, i, m, r, p] == [1, 0, 0, 0, 0]:
        return GESTURE_SAVE           # thumbs-up  👍

    if [i, m, r, p] == [1, 1, 0, 0]:
        return GESTURE_ERASE          # peace / scissors ✌️

    if [i, m, r, p] == [1, 0, 0, 0]:
        return GESTURE_DRAW           # pointing  ☝️

    return GESTURE_IDLE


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
