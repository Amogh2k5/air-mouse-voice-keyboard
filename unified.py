"""
Unified Gesture Control System
- Uses your existing gesture system (pinch click, fist scroll, etc.)
- Adds virtual keyboard support
- Screen pointing with finger tracking

Installation:
pip install opencv-python mediapipe pyautogui pynput

Usage:
python unified_gesture_control.py
"""

import cv2
import mediapipe as mp
import pyautogui
import math
import time
from pynput.keyboard import Controller
from enum import Enum

# ==================== CONFIGURATION ====================
class Config:
    # Camera
    CAMERA_INDEX = 0
    
    # Screen
    SCREEN_WIDTH, SCREEN_HEIGHT = pyautogui.size()
    
    # Gesture thresholds
    CLICK_HOLD_FRAMES = 3
    DOUBLE_CLICK_DELAY = 0.4
    PINCH_DISTANCE = 0.03
    SCROLL_THRESHOLD = 0.02
    SCROLL_COOLDOWN = 2
    MAX_SCROLL = 300
    
    # Mouse smoothing
    SMOOTH_FACTOR = 0.3
    
    # Hand area mapping
    X_MIN, X_MAX = 0.1, 0.9
    Y_MIN, Y_MAX = 0.1, 0.9
    
    # Zones (Y-axis thresholds in normalized coordinates)
    SCREEN_ZONE_MAX = 0.65   # Above this = screen control
    KEYBOARD_ZONE_MIN = 0.75 # Below this = keyboard
    
    # Keyboard
    KEYBOARD_ENABLED = True
    KEY_TAP_THRESHOLD = -0.08  # Z-depth for tap detection
    KEY_DEBOUNCE = 0.3
    
    # Visual
    SHOW_ZONES = True
    SHOW_KEYBOARD = True

# ==================== MODE ====================
class Mode(Enum):
    SCREEN_CONTROL = 1  # Mouse pointing + gestures
    KEYBOARD_MODE = 2   # Virtual keyboard typing

# ==================== MAIN SYSTEM ====================
class UnifiedGestureControl:
    def __init__(self):
        # Camera selection
        print("="*60)
        print("UNIFIED GESTURE CONTROL SYSTEM".center(60))
        print("="*60)
        print("\nSelect camera:")
        print("0 → Default / Laptop camera")
        print("1 → External camera")
        cam_index = int(input("Enter camera index: "))
        
        self.cap = cv2.VideoCapture(cam_index)
        if not self.cap.isOpened():
            print(f"Failed to open camera {cam_index}. Exiting.")
            exit()
        
        # MediaPipe setup
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=1,
            min_detection_confidence=0.7,
            min_tracking_confidence=0.7
        )
        self.mp_draw = mp.solutions.drawing_utils
        
        # Keyboard controller
        self.keyboard = Controller()
        
        # State management
        self.current_mode = Mode.SCREEN_CONTROL
        
        # Click states
        self.click_frames = 0
        self.right_click_frames = 0
        self.last_click_time = 0
        
        # Scroll states
        self.prev_fist_x = None
        self.prev_fist_y = None
        self.scroll_counter = 0
        
        # Mouse smoothing
        self.prev_x = 0
        self.prev_y = 0
        
        # Keyboard
        self.keyboard_layout = self._create_keyboard_layout()
        self.last_key_time = 0
        self.last_tapped_key = None
        
        print("\n📋 Controls:")
        print("  SCREEN ZONE (upper area):")
        print("    • Index finger pointing = Move cursor")
        print("    • Pinch (thumb+index) = Left click / Double click")
        print("    • Pinch (index+middle) = Right click")
        print("    • Fist = Scroll up/down")
        print("    • Two fingers = Scroll left/right")
        print("\n  KEYBOARD ZONE (lower area):")
        print("    • Move finger over key + tap = Type")
        print("\n🛑 Press 'q' to quit\n")
        print("="*60 + "\n")
    
    def _create_keyboard_layout(self):
        """Create virtual keyboard layout"""
        keyboard = {}
        
        # QWERTY layout
        keys_row1 = ['1','2','3','4','5','6','7','8','9','0']
        keys_row2 = ['q','w','e','r','t','y','u','i','o','p']
        keys_row3 = ['a','s','d','f','g','h','j','k','l']
        keys_row4 = ['z','x','c','v','b','n','m']
        
        all_rows = [keys_row1, keys_row2, keys_row3, keys_row4]
        
        keyboard_top = 0.75
        keyboard_bottom = 0.95
        keyboard_left = 0.05
        keyboard_right = 0.95
        
        for row_idx, row in enumerate(all_rows):
            row_height = (keyboard_bottom - keyboard_top) / len(all_rows)
            y = keyboard_top + row_idx * row_height
            
            for key_idx, key in enumerate(row):
                key_width = (keyboard_right - keyboard_left) / len(row)
                x = keyboard_left + key_idx * key_width
                
                keyboard[key] = {
                    'x': x,
                    'y': y,
                    'w': key_width * 0.9,  # Add spacing
                    'h': row_height * 0.9
                }
        
        # Space bar
        keyboard[' '] = {
            'x': 0.3,
            'y': keyboard_bottom,
            'w': 0.4,
            'h': 0.04
        }
        
        # Backspace
        keyboard['backspace'] = {
            'x': 0.85,
            'y': keyboard_top,
            'w': 0.1,
            'h': row_height * 0.9
        }
        
        return keyboard
    
    def distance(self, p1, p2):
        """Calculate distance between two landmarks"""
        return math.hypot(p1.x - p2.x, p1.y - p2.y)
    
    def is_fist(self, hand_landmarks):
        """Check if hand is making a fist"""
        folded = 0
        fingers = [(8,6),(12,10),(16,14),(20,18)]
        for tip, pip in fingers:
            if hand_landmarks.landmark[tip].y > hand_landmarks.landmark[pip].y:
                folded += 1
        return folded == 4
    
    def fingers_up(self, hand_landmarks):
        """Detect which fingers are extended"""
        fingers = []
        # Thumb
        fingers.append(hand_landmarks.landmark[4].x < hand_landmarks.landmark[3].x)
        # Index
        fingers.append(hand_landmarks.landmark[8].y < hand_landmarks.landmark[6].y)
        # Middle
        fingers.append(hand_landmarks.landmark[12].y < hand_landmarks.landmark[10].y)
        # Ring
        fingers.append(hand_landmarks.landmark[16].y < hand_landmarks.landmark[14].y)
        # Pinky
        fingers.append(hand_landmarks.landmark[20].y < hand_landmarks.landmark[18].y)
        return fingers
    
    def determine_mode(self, hand_landmarks):
        """Determine control mode based on hand position"""
        hand_y = hand_landmarks.landmark[9].y  # Middle of hand
        
        if hand_y > Config.KEYBOARD_ZONE_MIN and Config.KEYBOARD_ENABLED:
            return Mode.KEYBOARD_MODE
        else:
            return Mode.SCREEN_CONTROL
    
    def handle_screen_control(self, hand_landmarks, img):
        """Handle mouse control and gestures (your original code logic)"""
        index_tip = hand_landmarks.landmark[8]
        thumb_tip = hand_landmarks.landmark[4]
        middle_tip = hand_landmarks.landmark[12]
        
        finger_status = self.fingers_up(hand_landmarks)
        index_up = finger_status[1]
        middle_up = finger_status[2]
        ring_up = finger_status[3]
        pinky_up = finger_status[4]
        
        # Pinching detection
        left_pinching = self.distance(index_tip, thumb_tip) < Config.PINCH_DISTANCE
        right_pinching = self.distance(index_tip, middle_tip) < Config.PINCH_DISTANCE
        pinching = left_pinching or right_pinching
        
        left_click_text = ""
        right_click_text = ""
        scroll_text = ""
        
        # --- Pointer movement ---
        if index_up and not pinching:
            hand_x = min(max(index_tip.x, Config.X_MIN), Config.X_MAX)
            hand_y = min(max(index_tip.y, Config.Y_MIN), Config.Y_MAX)
            
            screen_x = (hand_x - Config.X_MIN) / (Config.X_MAX - Config.X_MIN) * Config.SCREEN_WIDTH
            screen_y = (hand_y - Config.Y_MIN) / (Config.Y_MAX - Config.Y_MIN) * Config.SCREEN_HEIGHT
            
            screen_x = self.prev_x + (screen_x - self.prev_x) * Config.SMOOTH_FACTOR
            screen_y = self.prev_y + (screen_y - self.prev_y) * Config.SMOOTH_FACTOR
            pyautogui.moveTo(screen_x, screen_y)
            self.prev_x, self.prev_y = screen_x, screen_y
        
        # --- Left Click / Double Click ---
        if left_pinching:
            self.click_frames += 1
            if self.click_frames == Config.CLICK_HOLD_FRAMES:
                now = time.time()
                if now - self.last_click_time <= Config.DOUBLE_CLICK_DELAY:
                    pyautogui.doubleClick()
                    left_click_text = "Double Click"
                    self.last_click_time = 0
                else:
                    pyautogui.click()
                    left_click_text = "Left Click"
                    self.last_click_time = now
        else:
            self.click_frames = 0
        
        # --- Right Click ---
        if right_pinching and not self.is_fist(hand_landmarks):
            self.right_click_frames += 1
            if self.right_click_frames == Config.CLICK_HOLD_FRAMES:
                pyautogui.rightClick()
                right_click_text = "Right Click"
        else:
            self.right_click_frames = 0
        
        # --- Vertical Scroll with Fist ---
        if self.is_fist(hand_landmarks):
            fist_x = hand_landmarks.landmark[0].x
            fist_y = hand_landmarks.landmark[0].y
            scroll_text = "Scrolling"
            
            if self.prev_fist_y is not None:
                delta_y = self.prev_fist_y - fist_y
                if abs(delta_y) > Config.SCROLL_THRESHOLD:
                    scroll_amount = int(delta_y * 1000)
                    scroll_amount = max(min(scroll_amount, Config.MAX_SCROLL), -Config.MAX_SCROLL)
                    pyautogui.scroll(scroll_amount)
                    self.scroll_counter = Config.SCROLL_COOLDOWN
            
            if self.prev_fist_x is not None and self.scroll_counter == 0:
                delta_x = fist_x - self.prev_fist_x
                if abs(delta_x) > Config.SCROLL_THRESHOLD:
                    scroll_amount = int(delta_x * 1000)
                    scroll_amount = max(min(scroll_amount, Config.MAX_SCROLL), -Config.MAX_SCROLL)
                    pyautogui.hscroll(scroll_amount)
                    self.scroll_counter = Config.SCROLL_COOLDOWN
            
            self.prev_fist_x = fist_x
            self.prev_fist_y = fist_y
        else:
            self.prev_fist_x = None
            self.prev_fist_y = None
        
        # --- Horizontal Scroll with Two Fingers ---
        two_finger_scroll = index_up and middle_up and not ring_up and not pinky_up
        if two_finger_scroll:
            hand_center_x = hand_landmarks.landmark[0].x
            if self.prev_fist_x is not None:
                delta_x = hand_center_x - self.prev_fist_x
                if abs(delta_x) > 0.01:
                    scroll_amount = int(delta_x * 1000)
                    scroll_amount = max(min(scroll_amount, Config.MAX_SCROLL), -Config.MAX_SCROLL)
                    pyautogui.hscroll(scroll_amount)
                    self.scroll_counter = Config.SCROLL_COOLDOWN
            self.prev_fist_x = hand_center_x
        else:
            if not self.is_fist(hand_landmarks):
                self.prev_fist_x = None
        
        # Reduce scroll spam
        if self.scroll_counter > 0:
            self.scroll_counter -= 1
        
        # Display feedback
        cv2.putText(img, left_click_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)
        cv2.putText(img, right_click_text, (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,0,255), 2)
        cv2.putText(img, scroll_text, (10, 110), cv2.FONT_HERSHEY_SIMPLEX, 1, (255,0,0), 2)
    
    def handle_keyboard_mode(self, hand_landmarks, img):
        """Handle virtual keyboard typing"""
        index_tip = hand_landmarks.landmark[8]
        
        current_time = time.time()
        
        # Check which key finger is over
        key_hovered = None
        for key, coords in self.keyboard_layout.items():
            x, y, w, h = coords['x'], coords['y'], coords['w'], coords['h']
            if (x <= index_tip.x <= x + w and y <= index_tip.y <= y + h):
                key_hovered = key
                
                # Detect tap (z-depth change)
                if index_tip.z < Config.KEY_TAP_THRESHOLD:
                    if current_time - self.last_key_time > Config.KEY_DEBOUNCE:
                        if key == 'backspace':
                            pyautogui.press('backspace')
                            print(f"⌨️  Backspace")
                        else:
                            self.keyboard.press(key)
                            self.keyboard.release(key)
                            print(f"⌨️  Typed: {key}")
                        
                        self.last_key_time = current_time
                        self.last_tapped_key = key
                break
        
        # Visual feedback
        if key_hovered:
            cv2.putText(img, f"Key: {key_hovered}", (10, 150), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 0), 2)
    
    def draw_ui(self, img, hand_landmarks, mode):
        """Draw visual feedback"""
        h, w, _ = img.shape
        
        # Draw hand landmarks
        self.mp_draw.draw_landmarks(img, hand_landmarks, self.mp_hands.HAND_CONNECTIONS)
        
        # Draw zones
        if Config.SHOW_ZONES:
            keyboard_y = int(Config.KEYBOARD_ZONE_MIN * h)
            cv2.line(img, (0, keyboard_y), (w, keyboard_y), (255, 255, 0), 2)
            
            if mode == Mode.SCREEN_CONTROL:
                cv2.putText(img, "SCREEN CONTROL MODE", (10, keyboard_y - 10),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            else:
                cv2.putText(img, "KEYBOARD MODE", (10, keyboard_y + 30),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
        
        # Draw keyboard layout
        if mode == Mode.KEYBOARD_MODE and Config.SHOW_KEYBOARD:
            for key, coords in self.keyboard_layout.items():
                x1 = int(coords['x'] * w)
                y1 = int(coords['y'] * h)
                x2 = int((coords['x'] + coords['w']) * w)
                y2 = int((coords['y'] + coords['h']) * h)
                
                cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 255), 2)
                
                # Key label
                label = "⌫" if key == 'backspace' else key
                cv2.putText(img, label, (x1 + 5, y1 + 25),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        return img
    
    def run(self):
        """Main loop"""
        try:
            while True:
                success, img = self.cap.read()
                if not success:
                    print("Failed to grab frame")
                    break
                
                img = cv2.flip(img, 1)
                img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                results = self.hands.process(img_rgb)
                
                if results.multi_hand_landmarks:
                    for hand_landmarks in results.multi_hand_landmarks:
                        # Determine mode
                        mode = self.determine_mode(hand_landmarks)
                        self.current_mode = mode
                        
                        # Handle based on mode
                        if mode == Mode.SCREEN_CONTROL:
                            self.handle_screen_control(hand_landmarks, img)
                        elif mode == Mode.KEYBOARD_MODE:
                            self.handle_keyboard_mode(hand_landmarks, img)
                        
                        # Draw UI
                        img = self.draw_ui(img, hand_landmarks, mode)
                else:
                    cv2.putText(img, "No hand detected", (10, 30),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                
                cv2.imshow("Unified Gesture Control", img)
                
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
                    
        finally:
            self.cap.release()
            cv2.destroyAllWindows()
            self.hands.close()
            print("\n👋 Exiting...")

# ==================== MAIN ====================
if __name__ == "__main__":
    try:
        controller = UnifiedGestureControl()
        controller.run()
    except KeyboardInterrupt:
        print("\n\n⚠️  Interrupted by user")
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()