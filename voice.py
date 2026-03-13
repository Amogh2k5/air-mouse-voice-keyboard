import deepspeech
import numpy as np
import sounddevice as sd
import queue
import keyboard
import os

# ----------------- CONFIG -----------------
MODEL_PATH = "deepspeech-0.9.3-models.pbmm"   # update if different
SCORER_PATH = "deepspeech-0.9.3-models.scorer"
SAMPLE_RATE = 16000
# ------------------------------------------

# Queue for audio chunks
q = queue.Queue()

# Callback to collect mic input
def callback(indata, frames, time, status):
    if status:
        print(status, flush=True)
    q.put(bytes(indata))

def main():
    print("Loading DeepSpeech model...")
    ds = deepspeech.Model(MODEL_PATH)
    if os.path.exists(SCORER_PATH):
        ds.enableExternalScorer(SCORER_PATH)
    print("✅ Model loaded successfully")

    # Streaming context for continuous recognition
    stream = ds.createStream()

    with sd.RawInputStream(samplerate=SAMPLE_RATE, blocksize=8000,
                           dtype='int16', channels=1, callback=callback):
        print("🎤 Voice typing started... (Press ESC to stop)")

        while True:
            if keyboard.is_pressed("esc"):
                print("👋 Stopping voice typing")
                break

            if not q.empty():
                data = q.get()
                stream.feedAudioContent(np.frombuffer(data, dtype=np.int16))
                text = stream.intermediateDecode()
                if text:
                    print("\rYou said: " + text, end="", flush=True)

        # Final result after stopping
        final_text = stream.finishStream()
        print("\n✅ Final transcription:", final_text)


if __name__ == "__main__":
    main()
