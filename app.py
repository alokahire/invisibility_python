import cv2
import numpy as np
import mediapipe as mp
from hand_gestures import fingers_up, classify_gesture

"""
Gesture-controlled "invisibility" demo
--------------------------------------
- Press 'b' to capture the background (without you in frame).
- Show a V/peace ✌️ sign to DISAPPEAR.
- Show only the index finger ☝️ to REAPPEAR.
- Press 'q' to quit.
If gestures feel jumpy, hold the gesture steady for a second.
"""

# --- Config ---
CAMERA_INDEX = 0
FRAME_WIDTH  = 1280 // 2   # 640
FRAME_HEIGHT = 720  // 2   # 360
SEG_THRESHOLD = 0.5
STABLE_FRAMES = 7          # frames to confirm a gesture
KERNEL_SIZE = 7            # mask smoothing

# --- Setup ---
cap = cv2.VideoCapture(CAMERA_INDEX)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)

if not cap.isOpened():
    raise SystemExit("❌ Could not open camera. Try changing CAMERA_INDEX in app.py from 0 to 1/2.")

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
hands = mp_hands.Hands(
    max_num_hands=1,
    min_detection_confidence=0.6,
    min_tracking_confidence=0.6,
    model_complexity=1,
)

mp_seg = mp.solutions.selfie_segmentation
segmenter = mp_seg.SelfieSegmentation(model_selection=1)

background = None
invisible_mode = False
v_count = 0
one_count = 0

print("\n=== Gesture Invisibility Demo ===")
print("1) Ensure good lighting and keep the camera steady.")
print("2) Move out of frame and press 'b' once to capture BACKGROUND.")
print("3) ✌️ V sign -> disappear    |    ☝️ index finger -> reappear")
print("4) Press 'q' to quit.\n")

def overlay_hud(img, status_text):
    hud = img.copy()
    h, w = img.shape[:2]
    # translucent bar
    cv2.rectangle(hud, (0,0), (w, 70), (0,0,0), -1)
    img = cv2.addWeighted(img, 1.0, hud, 0.4, 0)
    cv2.putText(img, status_text, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2, cv2.LINE_AA)
    cv2.putText(img, "b: capture background | q: quit", (12, 56), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255,255,255), 1, cv2.LINE_AA)
    return img

kernel = np.ones((KERNEL_SIZE, KERNEL_SIZE), np.uint8)

while True:
    ok, frame = cap.read()
    if not ok:
        print("⚠️ Frame grab failed. Exiting.")
        break

    frame = cv2.flip(frame, 1)  # mirror selfie view
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # --- Person segmentation ---
    seg = segmenter.process(rgb).segmentation_mask
    mask = (seg > SEG_THRESHOLD).astype(np.uint8)  # 1 where person
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_DILATE, kernel, iterations=1)
    mask = cv2.GaussianBlur(mask.astype(np.float32), (0,0), 3)
    mask3 = cv2.merge([mask, mask, mask])

    # --- Hand + gesture ---
    res = hands.process(rgb)
    gesture_label = "OTHER"
    if res.multi_hand_landmarks and res.multi_handedness:
        hand_lms = res.multi_hand_landmarks[0]
        handed_label = res.multi_handedness[0].classification[0].label  # "Right" or "Left"
        # draw landmarks
        mp.solutions.drawing_utils.draw_landmarks(
            frame, hand_lms, mp_hands.HAND_CONNECTIONS
        )
        # classify gesture
        fup = fingers_up(hand_lms.landmark, handed_label)
        gesture_label = classify_gesture(fup)

    # --- Gesture state machine ---
    if gesture_label == "V_SIGN":
        v_count += 1
        one_count = 0
    elif gesture_label == "ONE":
        one_count += 1
        v_count = 0
    else:
        v_count = max(0, v_count - 1)
        one_count = max(0, one_count - 1)

    if v_count >= STABLE_FRAMES:
        invisible_mode = True
        v_count = 0
    if one_count >= STABLE_FRAMES:
        invisible_mode = False
        one_count = 0

    # --- Composite output ---
    status = f"Mode: {'INVISIBLE' if invisible_mode else 'VISIBLE'} | Gesture: {gesture_label}"
    out = frame.copy()

    if invisible_mode and background is not None:
        # Replace person region with background
        bg = background.astype(np.float32)/255.0
        fr = frame.astype(np.float32)/255.0
        inv = (1.0 - mask3).astype(np.float32)
        comp = fr*inv + bg*mask3
        out = (comp*255).astype(np.uint8)
    elif invisible_mode and background is None:
        status += "  (Press 'b' to capture background!)"

    out = overlay_hud(out, status)

    cv2.imshow("Invisibility by Gesture (MediaPipe)", out)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break
    elif key == ord('b'):
        background = frame.copy()
        print("✅ Background captured. You can now use gestures to toggle invisibility.")
    # Optional manual toggles (debug)
    elif key == ord('v'):
        invisible_mode = True
    elif key == ord('o'):
        invisible_mode = False

cap.release()
cv2.destroyAllWindows()
