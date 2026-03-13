import cv2
import mediapipe as mp
import pyautogui
import math
import time

# --- Camera Selection ---
print("Select camera:")
print("0 → Default / Laptop camera")
print("1 → External camera")
cam_index = int(input("Enter camera index: "))

cap = cv2.VideoCapture(cam_index)
if not cap.isOpened():
    print(f"Failed to open camera {cam_index}. Exiting.")
    exit()

# --- Hand Detection ---
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)
mp_draw = mp.solutions.drawing_utils

screen_width, screen_height = pyautogui.size()

# --- States ---
click_frames = 0
right_click_frames = 0
CLICK_HOLD_FRAMES = 3

prev_hand_x, prev_hand_y = None, None
prev_fist_x, prev_fist_y = None, None

last_click_time = 0
DOUBLE_CLICK_DELAY = 0.4

smooth_factor = 0.3
scroll_threshold = 0.02
scroll_cooldown = 2
scroll_counter = 0
max_scroll = 300

movement_sensitivity = 2.0  # higher = faster pointer movement

# --- Utility functions ---
def distance(p1, p2):
    return math.hypot(p1.x - p2.x, p1.y - p2.y)

def is_fist(hand_landmarks):
    folded = 0
    fingers = [(8,6),(12,10),(16,14),(20,18)]
    for tip, pip in fingers:
        if hand_landmarks.landmark[tip].y > hand_landmarks.landmark[pip].y:
            folded += 1
    return folded == 4

def fingers_up(hand_landmarks):
    fingers = []
    fingers.append(hand_landmarks.landmark[4].x < hand_landmarks.landmark[3].x)  # thumb
    fingers.append(hand_landmarks.landmark[8].y < hand_landmarks.landmark[6].y)  # index
    fingers.append(hand_landmarks.landmark[12].y < hand_landmarks.landmark[10].y) # middle
    fingers.append(hand_landmarks.landmark[16].y < hand_landmarks.landmark[14].y) # ring
    fingers.append(hand_landmarks.landmark[20].y < hand_landmarks.landmark[18].y) # pinky
    return fingers


# --- Main Loop ---
while True:
    success, img = cap.read()
    if not success:
        print("Failed to grab frame")
        break

    img = cv2.flip(img, 1)
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    results = hands.process(img_rgb)

    left_click_text = ""
    right_click_text = ""
    scroll_text = ""

    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            mp_draw.draw_landmarks(img, hand_landmarks, mp_hands.HAND_CONNECTIONS)

            index_tip = hand_landmarks.landmark[8]
            thumb_tip = hand_landmarks.landmark[4]
            middle_tip = hand_landmarks.landmark[12]

            finger_status = fingers_up(hand_landmarks)
            index_up = finger_status[1]
            middle_up = finger_status[2]
            ring_up = finger_status[3]
            pinky_up = finger_status[4]

            left_pinching = distance(index_tip, thumb_tip) < 0.03
            right_pinching = distance(index_tip, middle_tip) < 0.03
            pinching = left_pinching or right_pinching

            # --- Pointer movement ---
            if index_up and not pinching:
                hand_x = index_tip.x
                hand_y = index_tip.y

                if prev_hand_x is not None and prev_hand_y is not None:
                    delta_x = (hand_x - prev_hand_x) * screen_width * movement_sensitivity
                    delta_y = (hand_y - prev_hand_y) * screen_height * movement_sensitivity

                    screen_x = pyautogui.position().x + delta_x * smooth_factor
                    screen_y = pyautogui.position().y + delta_y * smooth_factor

                    pyautogui.moveTo(screen_x, screen_y)

                prev_hand_x = hand_x
                prev_hand_y = hand_y
            else:
                prev_hand_x, prev_hand_y = None, None

            # --- Left click ---
            if left_pinching:
                click_frames += 1
                if click_frames == CLICK_HOLD_FRAMES:
                    now = time.time()
                    if now - last_click_time <= DOUBLE_CLICK_DELAY:
                        pyautogui.doubleClick()
                        left_click_text = "Double Click"
                        last_click_time = 0
                    else:
                        pyautogui.click()
                        left_click_text = "Left Click"
                        last_click_time = now
            else:
                click_frames = 0

            # --- Right click ---
            if right_pinching and not is_fist(hand_landmarks):
                right_click_frames += 1
                if right_click_frames == CLICK_HOLD_FRAMES:
                    pyautogui.rightClick()
                    right_click_text = "Right Click"
            else:
                right_click_frames = 0

            # --- Scrolling ---
            if is_fist(hand_landmarks):
                fist_x = hand_landmarks.landmark[0].x
                fist_y = hand_landmarks.landmark[0].y
                scroll_text = "Scrolling"

                if prev_fist_y is not None:
                    delta_y = prev_fist_y - fist_y
                    if abs(delta_y) > scroll_threshold:
                        scroll_amount = int(delta_y * 1000)
                        scroll_amount = max(min(scroll_amount, max_scroll), -max_scroll)
                        pyautogui.scroll(scroll_amount)
                        scroll_counter = scroll_cooldown

                prev_fist_x = fist_x
                prev_fist_y = fist_y
            else:
                prev_fist_x, prev_fist_y = None, None

    # --- Visual indicators ---
    cv2.putText(img, left_click_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)
    cv2.putText(img, right_click_text, (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,0,255), 2)
    cv2.putText(img, scroll_text, (10, 110), cv2.FONT_HERSHEY_SIMPLEX, 1, (255,0,0), 2)

    cv2.imshow("Air Mouse", img)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break
