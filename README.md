# Gesture-Controlled Invisibility (Python, OpenCV + MediaPipe)

Make yourself *vanish* from the webcam using **Computer Vision**:
- Show a **V/peace sign** ✌️ to disappear.
- Show **index finger only** ☝️ to reappear.
- No green cloth / color tricks! Uses **person segmentation** + **hand gesture recognition**.

---

## 1) Prereqs
- Python **3.11 or 3.12** recommended.
  > If you're on 3.13 and `pip install mediapipe` fails, create a 3.12 virtual env.
- A working webcam.
- VS Code (with Python extension).

## 2) Quick Start (VS Code)
```bash
# Open a terminal in VS Code inside this folder
python -m venv .venv
# Windows PowerShell
.venv\Scripts\Activate.ps1
# macOS/Linux
# source .venv/bin/activate

pip install --upgrade pip
pip install -r requirements.txt

python app.py
```

## 3) How to use
1. Stand **out of frame** and press **`b`** to capture the background.
2. Come back into frame.
3. ✌️ Make a **V sign** steadily for ~1 second → you **disappear**.
4. ☝️ Show **only index finger** for ~1 second → you **reappear**.
5. Press **`q`** to quit.
> Tip: Good lighting and a plain background give best results.

## 4) Files
- `app.py` — main app: webcam, segmentation, gesture control, compositing.
- `hand_gestures.py` — tiny helper to detect V sign / index-only from hand landmarks.
- `requirements.txt` — dependencies.
- `README.md` — these instructions.

## 5) Troubleshooting
- **Camera won't open**: change `CAMERA_INDEX` in `app.py` from `0` to `1`/`2`.
- **'mediapipe' failed to install**: use Python 3.12 and re-create the venv.
- **Edges look rough**: increase `KERNEL_SIZE` or add stronger blur.
- **Mask inverted**: change `SEG_THRESHOLD` between `0.3` and `0.7`.
- **Low FPS**: reduce `FRAME_WIDTH/HEIGHT`.

## 6) How it works (in short)
- MediaPipe **Selfie Segmentation** gives a *person mask* each frame.
- When invisible: we **replace your pixels** with pixels from the saved **background**.
- MediaPipe **Hands** gives 21 hand landmarks → we classify simple patterns:
  - V/peace = index & middle up; ring & pinky down → **disappear**
  - Index only = only index up → **reappear**

Enjoy!





<!-- cd C:\Users\admin\Videos\Desktop\invisible-python
.\.venv\Scripts\Activate.ps1
python app.py -->
