import pyautogui
import os
import sounddevice as sd
import queue
import json
from vosk import Model, KaldiRecognizer
import threading
import sys
import keyboard  # pip install keyboard

# -------------------- Vosk Setup --------------------
MODEL_PATH = os.path.join(os.path.dirname(__file__), "vosk-model-small-en-us-0.15")  # US English model path
SAMPLE_RATE = 16000

model = Model(MODEL_PATH)
rec = KaldiRecognizer(model, SAMPLE_RATE)

audio_queue = queue.Queue()
stop_flag = False

# -------------------- Audio callback --------------------
def audio_callback(indata, frames, time, status):
    if status:
        print(status)
    audio_queue.put(indata.copy().tobytes())

# -------------------- Voice typing function --------------------
def voice_typing():
    global stop_flag
    buffer = b""
    print("🎤 Voice Typing started… Speak into mic")
    while not stop_flag:
        data = audio_queue.get()
        buffer += data

        # Process every 0.5 seconds
        if len(buffer) >= int(SAMPLE_RATE * 0.5 * 2):  # int16 = 2 bytes
            if rec.AcceptWaveform(buffer):
                result = json.loads(rec.Result())
                text = result.get("text", "")
                if text:
                    print("You said:", text)
                    pyautogui.typewrite(text + " ")
            buffer = b""

# -------------------- Start microphone stream --------------------
stream = sd.InputStream(
    samplerate=SAMPLE_RATE,
    channels=1,
    dtype='int16',
    callback=audio_callback
)
stream.start()

# -------------------- Start voice typing in a separate thread --------------------
threading.Thread(target=voice_typing, daemon=True).start()

# -------------------- Keep program running until ESC --------------------
print("Press ESC to stop the program")
try:
    while True:
        if keyboard.is_pressed('esc'):
            print("Program stopped by user")
            stop_flag = True
            stream.stop()
            stream.close()
            sys.exit()
except KeyboardInterrupt:
    stop_flag = True
    print("Exiting...")
    sys.exit()
