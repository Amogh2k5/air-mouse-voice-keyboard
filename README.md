# ✋ Hands-Free PC Control System
### PEC Final Year Project

A Python-based computer vision system that lets you control your PC **without touching it** — using hand gestures, a virtual air keyboard, and voice commands.

---

## 🚀 Features

| Feature | Script | Description |
|---|---|---|
| 🖱️ Air Mouse | `unified.py` / `mouse.py` | Control cursor with your index finger |
| 👆 Click / Double-click | `unified.py` | Pinch thumb + index finger |
| 🖱️ Right Click | `unified.py` | Pinch index + middle finger |
| ✊ Scroll | `unified.py` | Make a fist and move hand |
| ⌨️ Virtual Keyboard | `unified.py` | Move hand to lower zone to type in the air |
| 🎤 Voice Typing (Whisper) | `test.py` | Auto-type using OpenAI Whisper |
| 🎤 Voice Typing (Vosk) | `vosk_voice_typing.py` | Lightweight offline voice typing |
| 🎤 Voice Typing (DeepSpeech) | `voice.py` | Mozilla DeepSpeech voice typing |
| 📷 Object Detection | `bhumit.py` / `bhumitgui.py` | Detect 80 objects using YOLOv4-tiny |

---

## 🛠️ Installation

### 1. Clone the repository
```bash
git clone https://github.com/Amogh2k5/air-mouse-voice-keyboard.git
cd air-mouse-voice-keyboard
```

### 2. Create a virtual environment (recommended)
```bash
python -m venv .venv
.venv\Scripts\activate     # Windows
source .venv/bin/activate  # Mac/Linux
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

---

## 📥 Download Model Files (Not included — too large for GitHub)

### YOLOv4-tiny (Object Detection)
Download these and place them in the project root:
- [`yolov4-tiny.weights`](https://github.com/AlexeyAB/darknet/releases/download/darknet_yolo_v4_pre/yolov4-tiny.weights)
- [`yolov4-tiny.cfg`](https://raw.githubusercontent.com/AlexeyAB/darknet/master/cfg/yolov4-tiny.cfg)
- [`coco.names`](https://raw.githubusercontent.com/pjreddie/darknet/master/data/coco.names)

### DeepSpeech (for `voice.py`)
Download from [Mozilla DeepSpeech v0.9.3 releases](https://github.com/mozilla/DeepSpeech/releases/tag/v0.9.3):
- `deepspeech-0.9.3-models.pbmm`
- `deepspeech-0.9.3-models.scorer`

### Vosk (for `vosk_voice_typing.py`)
Download a model from [alphacephei.com/vosk/models](https://alphacephei.com/vosk/models) and extract it to the project root.
Recommended: `vosk-model-small-en-us-0.15`

> Whisper (`test.py`) downloads its model automatically on first run.

---

## ▶️ Usage

### Main System (Gesture Control + Virtual Keyboard)
```bash
python unified.py
```

### Gesture Mouse Only
```bash
python mouse.py
```

### Voice Typing (Whisper — best accuracy)
```bash
python test.py
```

### Voice Typing (Vosk — fastest)
```bash
python vosk_voice_typing.py
```

### Object Detection (GUI)
```bash
python bhumitgui.py
```

---

## 🤌 Gesture Guide

| Gesture | Action |
|---|---|
| ☝️ Index finger up | Move cursor |
| 🤏 Thumb + Index pinch | Left click / Double click |
| ✌️ Index + Middle pinch | Right click |
| ✊ Fist — move up/down | Scroll vertically |
| Hand in lower zone | Switch to virtual keyboard mode |

---

## 📦 Tech Stack

- **OpenCV** — Camera & video processing
- **MediaPipe** — Real-time hand landmark detection
- **PyAutoGUI / pynput** — Mouse & keyboard automation
- **YOLOv4-tiny** — Object detection (80 COCO classes)
- **OpenAI Whisper** — Speech-to-text (highly accurate)
- **Vosk** — Lightweight offline speech recognition
- **DeepSpeech** — Mozilla's offline STT engine
- **Flask** — Web-based script controller
- **Tkinter + Pillow** — Desktop GUI for object detection

---

## 📋 Requirements

- Python 3.8–3.10 (DeepSpeech does **not** support Python 3.11+)
- Webcam
- Microphone (for voice features)
- Windows / Linux / macOS
