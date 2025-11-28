import cv2
import mediapipe as mp
import math
import time
import serial
import os
import sys
import numpy as np  # needed for video frame tiling

# ----------------- CONFIG -----------------
SERIAL_PORT = "COM5"      # <-- change this to your Arduino port
BAUD_RATE = 115200

VIDEO_DEVICE_INDEX = 1     # camera index
NAMASTE_THRESHOLD = 0.5    # for 3-second hold (pose detection)
COUNTDOWN_CONF_THRESH = 0.8  # required confidence to advance countdown
REQUIRED_HOLD_TIME = 3.0   # seconds to hold Namaste to trigger effect

EFFECT_DURATION = 10.0     # seconds servo=90 + rainbow LEDs

UI_WINDOW_NAME = "Namaste Pose Kiosk"
PREVIEW_WINDOW_NAME = "Camera Preview"

UI_WIDTH = 1600
UI_HEIGHT = 900

BUTTON_WIDTH = 300
BUTTON_HEIGHT = 80


# ----------------- SERIAL HELPERS -----------------
def open_serial():
    try:
        ser = serial.Serial(SERIAL_PORT, BAUD_RATE, timeout=0.1)
        time.sleep(2.0)  # let Arduino reset
        print(f"[INFO] Serial connected on {SERIAL_PORT} at {BAUD_RATE}")
        return ser
    except Exception as e:
        print(f"[WARN] Could not open serial port {SERIAL_PORT}: {e}")
        print("[WARN] Running in 'no hardware' mode (no servo / LEDs).")
        return None


def send_line(ser, text: str):
    if ser is None:
        print(f"[SIM] Would send: {text}")
        return
    try:
        ser.write((text + "\n").encode("utf-8"))
        ser.flush()
        print(f"[SERIAL] Sent: {text}")
    except Exception as e:
        print(f"[ERROR] Failed to send '{text}': {e}")


def set_servo_angle(ser, angle: int):
    send_line(ser, f"SERVO:{angle}")


def leds_red(ser):
    send_line(ser, "LED:RED")


def leds_off(ser):
    send_line(ser, "LED:OFF")


def leds_rainbow_on(ser):
    send_line(ser, "LED:RAINBOW_ON")


def leds_rainbow_off(ser):
    send_line(ser, "LED:RAINBOW_OFF")


def poll_serial(ser):
    if ser is None:
        return
    try:
        while ser.in_waiting:
            line = ser.readline().decode("utf-8", errors="ignore").strip()
            if line:
                print(f"[ARDUINO] {line}")
    except Exception as e:
        print(f"[WARN] Error reading serial: {e}")


# ----------------- POSE / CONFIDENCE HELPERS -----------------
def landmark_distance(p1, p2):
    return math.sqrt((p1.x - p2.x) ** 2 + (p1.y - p2.y) ** 2)


def compute_namaste_confidence(landmarks, pose_module):
    """
    Same idea as your PyQt version:
    - Compare wrist distance to shoulder distance
    - Map to confidence [0, 1]
    - Slight boost when above threshold
    """
    idx = pose_module.PoseLandmark
    left_wrist = landmarks[idx.LEFT_WRIST.value]
    right_wrist = landmarks[idx.RIGHT_WRIST.value]
    left_shoulder = landmarks[idx.LEFT_SHOULDER.value]
    right_shoulder = landmarks[idx.RIGHT_SHOULDER.value]

    dist_wrists = landmark_distance(left_wrist, right_wrist)
    dist_shoulders = landmark_distance(left_shoulder, right_shoulder)

    if dist_shoulders == 0:
        return 0.0

    raw_conf = 1.0 - (dist_wrists / dist_shoulders)
    conf = max(0.0, min(1.0, raw_conf))

    if conf > NAMASTE_THRESHOLD:
        conf = min(1.0, conf + 0.2)

    return conf


# ----------------- UI DRAWING HELPERS -----------------
def draw_ui_detection(
    base_frame,
    namaste_left,
    namaste_right,
    confidence,
    progress_value,
    button_rect,
):
    """
    Draw the detection UI:
      - Title text
      - Left & right Namaste images
      - Start button
      - Confidence label
      - Progress bar
    """
    frame = base_frame.copy()
    frame[:] = (245, 245, 255)

    h, w, _ = frame.shape

    # Title text
    title_text = "Do namaste pose for 3 seconds"
    cv2.putText(
        frame,
        title_text,
        (int(0.5 * (w - 700)), 80),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.4,
        (0, 0, 0),
        3,
        cv2.LINE_AA,
    )

    # Left image
    if namaste_left is not None:
        nh, nw, _ = namaste_left.shape
        target_h = int(h * 0.7)
        scale = target_h / nh
        new_w = int(nw * scale)
        resized_left = cv2.resize(namaste_left, (new_w, target_h))
        x_offset = int(w * 0.05)
        y_offset = int((h - target_h) / 2)
        frame[y_offset : y_offset + target_h, x_offset : x_offset + new_w] = resized_left

    # Right image
    if namaste_right is not None:
        nh, nw, _ = namaste_right.shape
        target_h = int(h * 0.7)
        scale = target_h / nh
        new_w = int(nw * scale)
        resized_right = cv2.resize(namaste_right, (new_w, target_h))
        x_offset = w - int(w * 0.05) - new_w
        y_offset = int((h - target_h) / 2)
        frame[y_offset : y_offset + target_h, x_offset : x_offset + new_w] = resized_right

    # Start button
    x, y, bw, bh = button_rect
    cv2.rectangle(frame, (x, y), (x + bw, y + bh), (76, 175, 80), -1)
    cv2.rectangle(frame, (x, y), (x + bw, y + bh), (56, 142, 60), 3)
    text = "Start"
    text_size, _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 1.2, 2)
    tx = x + (bw - text_size[0]) // 2
    ty = y + (bh + text_size[1]) // 2
    cv2.putText(
        frame,
        text,
        (tx, ty),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.2,
        (255, 255, 255),
        3,
        cv2.LINE_AA,
    )

    # Confidence label
    conf_text = f"Confidence: {confidence:.2f}"
    cv2.putText(
        frame,
        conf_text,
        (x, y + bh + 50),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (0, 0, 0),
        2,
        cv2.LINE_AA,
    )

    # Progress bar
    bar_margin = 100
    bar_top = h - 80
    bar_height = 30
    cv2.rectangle(
        frame,
        (bar_margin, bar_top),
        (w - bar_margin, bar_top + bar_height),
        (33, 150, 243),
        3,
    )

    # Filled chunk
    bar_width = (w - 2 * bar_margin)
    filled_width = int(bar_width * (progress_value / 100.0))
    cv2.rectangle(
        frame,
        (bar_margin, bar_top),
        (bar_margin + filled_width, bar_top + bar_height),
        (100, 181, 246),
        -1,
    )

    # Progress text
    p_text = f"{int(progress_value)}%"
    p_size, _ = cv2.getTextSize(p_text, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
    px = int((w - p_size[0]) / 2)
    py = bar_top + bar_height - 5
    cv2.putText(
        frame,
        p_text,
        (px, py),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 0, 0),
        2,
        cv2.LINE_AA,
    )

    return frame


def draw_video_frame(video_frame):
    """
    Fit video frame into UI window size.
    """
    if video_frame is None:
        return 255 * np.ones((UI_HEIGHT, UI_WIDTH, 3), dtype=np.uint8)

    vh, vw, _ = video_frame.shape
    scale = min(UI_WIDTH / vw, UI_HEIGHT / vh)
    new_w = int(vw * scale)
    new_h = int(vh * scale)
    resized = cv2.resize(video_frame, (new_w, new_h))
    frame = 255 * np.ones((UI_HEIGHT, UI_WIDTH, 3), dtype=np.uint8)

    x_offset = (UI_WIDTH - new_w) // 2
    y_offset = (UI_HEIGHT - new_h) // 2
    frame[y_offset : y_offset + new_h, x_offset : x_offset + new_w] = resized
    return frame


# ----------------- MOUSE HANDLING -----------------
button_clicked_flag = False


def mouse_callback(event, x, y, flags, param):
    global button_clicked_flag
    button_rect = param  # (x, y, w, h)
    if event == cv2.EVENT_LBUTTONDOWN:
        bx, by, bw, bh = button_rect
        if bx <= x <= bx + bw and by <= y <= by + bh:
            button_clicked_flag = True


# ----------------- MAIN -----------------
def main():
    global button_clicked_flag

    # --- Paths ---
    script_dir = os.path.dirname(os.path.abspath(__file__))
    img1_path = os.path.join(script_dir, "namaste1.png")
    img2_path = os.path.join(script_dir, "namaste2.png")
    video_path = os.path.join(script_dir, "gates.mp4")

    if not os.path.exists(img1_path) or not os.path.exists(img2_path):
        print("[ERROR] namaste1.png or namaste2.png not found in script folder.")
        sys.exit(1)
    if not os.path.exists(video_path):
        print("[WARN] gates.mp4 not found. Video playback will be skipped.")

    namaste_left = cv2.imread(img1_path)
    namaste_right = cv2.imread(img2_path)

    # Serial
    ser = open_serial()
    set_servo_angle(ser, 0)
    leds_red(ser)

    # MediaPipe Pose
    mp_pose = mp.solutions.pose
    pose = mp_pose.Pose(
        static_image_mode=False,
        model_complexity=1,
        enable_segmentation=False,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    mp_drawing = mp.solutions.drawing_utils

    # Camera
    cam = cv2.VideoCapture(VIDEO_DEVICE_INDEX)
    if not cam.isOpened():
        print(f"[ERROR] Cannot open camera index {VIDEO_DEVICE_INDEX}")
        sys.exit(1)

    cv2.namedWindow(UI_WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(UI_WINDOW_NAME, UI_WIDTH, UI_HEIGHT)

    button_x = (UI_WIDTH - BUTTON_WIDTH) // 2
    button_y = UI_HEIGHT // 2 - BUTTON_HEIGHT // 2
    button_rect = (button_x, button_y, BUTTON_WIDTH, BUTTON_HEIGHT)

    cv2.setMouseCallback(UI_WINDOW_NAME, mouse_callback, button_rect)

    # State variables
    current_confidence = 0.0
    pose_hold_start = None
    pose_triggered = False

    effect_active = False
    effect_start_time = None

    countdown_active = False
    countdown_progress = 0.0
    countdown_start_time = None
    COUNTDOWN_DURATION = 3.0  # seconds

    mode = "detection"  # or "video"
    video_cap = None

    print("Controls: 'q' to quit. Click 'Start' or hold Namaste. Camera preview in separate window.")

    while True:
        poll_serial(ser)

        # Read camera frame
        ret_cam, cam_frame = cam.read()
        if not ret_cam:
            print("[WARN] Failed to read camera frame.")
            break

        # Pose detection
        cam_frame_rgb = cv2.cvtColor(cam_frame, cv2.COLOR_BGR2RGB)
        results = pose.process(cam_frame_rgb)

        now = time.time()

        if results.pose_landmarks:
            landmarks = results.pose_landmarks.landmark
            current_confidence = compute_namaste_confidence(landmarks, mp_pose)

            # Show skeleton overlay in preview
            preview_frame = cam_frame.copy()
            mp_drawing.draw_landmarks(
                preview_frame,
                results.pose_landmarks,
                mp_pose.POSE_CONNECTIONS,
                mp_drawing.DrawingSpec(color=(0, 255, 0), thickness=2, circle_radius=2),
                mp_drawing.DrawingSpec(color=(0, 0, 255), thickness=2, circle_radius=2),
            )

            # 3-second Namaste hold to trigger effect + countdown
            if current_confidence > NAMASTE_THRESHOLD:
                if pose_hold_start is None:
                    pose_hold_start = now
                elif not pose_triggered and now - pose_hold_start >= REQUIRED_HOLD_TIME:
                    print(">>> Namaste pose held 3s: pose_detected.")
                    pose_triggered = True
                    # Start hardware effect
                    if not effect_active:
                        print(">>> Starting servo+LED effect.")
                        set_servo_angle(ser, 90)
                        leds_rainbow_on(ser)
                        effect_active = True
                        effect_start_time = now
                    # Start countdown (like PyQt handle_pose_detected)
                    if not countdown_active:
                        print(">>> Starting countdown.")
                        countdown_active = True
                        countdown_progress = 0.0
                        countdown_start_time = now
            else:
                pose_hold_start = None
        else:
            current_confidence = 0.0
            pose_hold_start = None
            preview_frame = cam_frame.copy()

        # Show preview window
        preview_small = cv2.resize(preview_frame, (400, 300))
        cv2.imshow(PREVIEW_WINDOW_NAME, preview_small)

        # Manage effect timeout
        if effect_active and effect_start_time is not None:
            if now - effect_start_time >= EFFECT_DURATION:
                print(">>> Effect duration finished. Resetting servo & LEDs.")
                set_servo_angle(ser, 0)
                leds_rainbow_off(ser)  # Arduino driver can set red again
                effect_active = False
                effect_start_time = None

        # MODE HANDLING
        if mode == "video":
            # Ensure video capture opened
            if video_cap is None:
                if os.path.exists(video_path):
                    video_cap = cv2.VideoCapture(video_path)
                    if not video_cap.isOpened():
                        print("[ERROR] Cannot open video. Returning to detection.")
                        mode = "detection"
                        video_cap = None
                else:
                    print("[WARN] Video file missing. Returning to detection.")
                    mode = "detection"
                    video_cap = None

            ui_frame = 255 * np.ones((UI_HEIGHT, UI_WIDTH, 3), dtype=np.uint8)

            if video_cap is not None and video_cap.isOpened():
                ret_v, vframe = video_cap.read()
                if not ret_v:
                    print(">>> Video finished. Returning to detection.")
                    video_cap.release()
                    video_cap = None
                    mode = "detection"
                    # reset state for next round
                    pose_triggered = False
                    countdown_active = False
                    countdown_progress = 0.0
                    countdown_start_time = None
                else:
                    ui_frame = draw_video_frame(vframe)
            else:
                # Fallback to detection mode if video couldn't open
                mode = "detection"
                pose_triggered = False
                countdown_active = False
                countdown_progress = 0.0
                countdown_start_time = None

        else:
            # DETECTION MODE
            # Manual Start button (like original UI)
            if button_clicked_flag:
                if not countdown_active:
                    print("[UI] Start button clicked – starting countdown.")
                    countdown_active = True
                    countdown_progress = 0.0
                    countdown_start_time = now
                button_clicked_flag = False

            # Update countdown (only if active)
            if countdown_active:
                if current_confidence >= COUNTDOWN_CONF_THRESH:
                    elapsed = now - countdown_start_time
                    progress = (elapsed / COUNTDOWN_DURATION) * 100.0
                    countdown_progress = max(countdown_progress, progress)
                    if countdown_progress >= 100.0:
                        countdown_progress = 100.0
                        countdown_active = False
                        pose_triggered = False
                        print(">>> Countdown complete. Starting video playback.")
                        mode = "video"
                        # video_cap will open at top of VIDEO mode next loop
                else:
                    # reset if confidence drops
                    countdown_progress = 0.0
                    countdown_start_time = now
            else:
                countdown_progress = 0.0

            base_frame = 255 * np.ones((UI_HEIGHT, UI_WIDTH, 3), dtype=np.uint8)
            ui_frame = draw_ui_detection(
                base_frame,
                namaste_left,
                namaste_right,
                current_confidence,
                countdown_progress,
                button_rect,
            )

        # Show main UI frame
        cv2.imshow(UI_WINDOW_NAME, ui_frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q") or key == 27:  # 'q' or ESC
            print("[INFO] Quit requested.")
            break

    # Cleanup
    cam.release()
    if video_cap is not None:
        video_cap.release()
    pose.close()
    cv2.destroyAllWindows()
    if ser is not None:
        leds_off(ser)
        set_servo_angle(ser, 0)
        ser.close()
        print("[INFO] Serial closed.")


if __name__ == "__main__":
    main()
