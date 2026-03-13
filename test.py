import whisper
import pyaudio
import numpy as np
import keyboard
import threading
import queue
import pyautogui
import time

# ============== CONFIG ==============
MODEL_SIZE = "base"
SAMPLE_RATE = 16000
CHUNK_SIZE = 2048
AUTO_TYPE = True
TYPING_SPEED = 0.02
# ====================================

print("="*60)
print("🎤 WHISPER SPEECH-TO-TEXT")
print("="*60)
print(f"\n Loading model '{MODEL_SIZE}'...")

try:
    model = whisper.load_model(MODEL_SIZE)
    print("✅ Model loaded!\n")
except Exception as e:
    print(f"❌ Failed to load model: {e}")
    exit(1)

audio_queue = queue.Queue()
is_recording = False

def list_audio_devices():
    """List all audio devices"""
    p = pyaudio.PyAudio()
    print("="*60)
    print("🔊 AUDIO DEVICES")
    print("="*60)
    
    default_input = p.get_default_input_device_info()
    
    for i in range(p.get_device_count()):
        info = p.get_device_info_by_index(i)
        if info['maxInputChannels'] > 0:
            marker = "✅ DEFAULT" if i == default_input['index'] else "  "
            print(f"[{i}] {marker} {info['name']}")
    
    p.terminate()
    return default_input['index']

def record_audio(device_index=None):
    """Record audio from microphone"""
    global is_recording
    
    p = pyaudio.PyAudio()
    stream = None
    
    try:
        print("\n" + "="*60)
        print("🎤 STARTING RECORDING")
        print("="*60)
        print("💬 Speak naturally")
        if AUTO_TYPE:
            print("⌨️  Auto-typing ENABLED - click in text editor first")
        print("🛑 Press ESC to stop\n")
        
        input("Press ENTER to begin...")
        
        # Open audio stream with error handling
        try:
            stream = p.open(
                format=pyaudio.paInt16,
                channels=1,
                rate=SAMPLE_RATE,
                input=True,
                input_device_index=device_index,
                frames_per_buffer=CHUNK_SIZE,
                start=False
            )
        except OSError as e:
            print(f"\n❌ Cannot open device {device_index}")
            print("   Trying default device instead...")
            stream = p.open(
                format=pyaudio.paInt16,
                channels=1,
                rate=SAMPLE_RATE,
                input=True,
                frames_per_buffer=CHUNK_SIZE,
                start=False
            )
        
        stream.start_stream()
        
        buffer = []
        silence_count = 0
        
        while is_recording:
            try:
                # Read audio chunk
                data = stream.read(CHUNK_SIZE, exception_on_overflow=False)
                audio_chunk = np.frombuffer(data, dtype=np.int16).astype(np.float32)
                
                buffer.extend(audio_chunk)
                
                # Simple silence detection
                amplitude = np.abs(audio_chunk).mean()
                
                if amplitude < 300:  # Silence
                    silence_count += 1
                else:
                    silence_count = 0
                    print("🔴 Recording..." + " "*30, end="\r", flush=True)
                
                # If buffer is full and we detect silence, transcribe
                if len(buffer) >= SAMPLE_RATE * 2 and silence_count > 8:
                    audio_array = np.array(buffer, dtype=np.float32) / 32768.0
                    audio_queue.put(audio_array)
                    buffer = []
                    silence_count = 0
                    print(" "*50, end="\r")
                    
            except Exception as e:
                print(f"\n⚠️  Error reading audio: {e}")
                continue
    
    except KeyboardInterrupt:
        pass
    finally:
        if stream:
            stream.stop_stream()
            stream.close()
        p.terminate()
        print("\n✅ Recording stopped")

def transcribe_worker():
    """Transcribe audio from queue"""
    global is_recording
    
    while is_recording or not audio_queue.empty():
        try:
            audio = audio_queue.get(timeout=1)
            
            print("🔄 Transcribing...", end="\r", flush=True)
            
            # Transcribe
            result = model.transcribe(audio, fp16=False, language="en")
            text = result["text"].strip()
            
            print(" "*50, end="\r")
            
            if text:
                print(f"\n💬 {text}\n")
                
                if AUTO_TYPE:
                    print("✍️  Typing...", end="", flush=True)
                    try:
                        pyautogui.write(text + " ", interval=TYPING_SPEED)
                        print(" ✅")
                    except Exception as e:
                        print(f"\n⚠️  Type error: {e}")
                
                print("-"*60)
            
            audio_queue.task_done()
            
        except queue.Empty:
            continue
        except Exception as e:
            print(f"\n❌ Transcription error: {e}")

def main():
    global is_recording
    
    # List devices
    default_device = list_audio_devices()
    
    print("\n" + "="*60)
    device_input = input("\nEnter device number (or Enter for default): ").strip()
    
    if device_input.isdigit():
        device_index = int(device_input)
        print(f"Using device {device_index}")
    else:
        device_index = None
        print(f"Using default device")
    
    is_recording = True
    
    # Start threads
    record_thread = threading.Thread(target=record_audio, args=(device_index,), daemon=True)
    transcribe_thread = threading.Thread(target=transcribe_worker, daemon=True)
    
    record_thread.start()
    transcribe_thread.start()
    
    # Wait for ESC
    try:
        keyboard.wait('esc')
    except:
        pass
    
    is_recording = False
    
    print("\n\n" + "="*60)
    print("👋 STOPPING")
    print("="*60)
    
    record_thread.join(timeout=3)
    transcribe_thread.join(timeout=5)
    
    print("\n✅ Done!\n")

if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()