from typing import List, Optional
import math

# MediaPipe indices for fingertips and pip joints
TIP_IDS = [4, 8, 12, 16, 20]
PIP_IDS = [3, 6, 10, 14, 18]

def _is_thumb_up(lm, handedness: str) -> bool:
    """
    Very simple thumb detection using x-position relative to IP joint.
    For right hand: thumb tip x < IP x when extended (pointing left in image)
    For left hand:  thumb tip x > IP x when extended (pointing right in image)
    """
    tip = lm[TIP_IDS[0]]
    ip  = lm[PIP_IDS[0]]
    if handedness.lower().startswith("right"):
        return tip.x < ip.x - 0.02
    else:
        return tip.x > ip.x + 0.02

def _is_finger_up(lm, tip_id: int, pip_id: int) -> bool:
    """Finger is 'up' if tip y is above (smaller than) PIP y in image coords."""
    return lm[tip_id].y < lm[pip_id].y - 0.02

def fingers_up(landmarks, handedness_label: str) -> List[bool]:
    """
    Returns [thumb, index, middle, ring, pinky] as booleans.
    `landmarks` should be a list of 21 normalized landmarks (x,y,z) from MediaPipe.
    """
    lm = landmarks
    thumb = _is_thumb_up(lm, handedness_label)
    index = _is_finger_up(lm, TIP_IDS[1], PIP_IDS[1])
    middle= _is_finger_up(lm, TIP_IDS[2], PIP_IDS[2])
    ring  = _is_finger_up(lm, TIP_IDS[3], PIP_IDS[3])
    pinky = _is_finger_up(lm, TIP_IDS[4], PIP_IDS[4])
    return [thumb, index, middle, ring, pinky]

def classify_gesture(fingers: List[bool]) -> str:
    """
    Classify into a few simple gestures:
    - 'V_SIGN'      -> index and middle up, ring & pinky down (thumb don't care)
    - 'ONE'         -> only index up (thumb don't care)
    - 'OTHER'       -> anything else
    """
    thumb, index, middle, ring, pinky = fingers
    if index and middle and not ring and not pinky:
        return "V_SIGN"
    if index and not middle and not ring and not pinky:
        return "ONE"
    return "OTHER"
