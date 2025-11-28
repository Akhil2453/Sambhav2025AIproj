import cv2
import math
import time
import mediapipe as mp
import serial

# ----------------- CONFIG -----------------
VIDEO_DEVICE_INDEX = 1        # your camera index
SERIAL_PORT = "COM5"          # <-- change to your Arduino port
BAUD_RATE = 115200

# Namaste detection
NAMASTE_THRESHOLD = 0.7       # can calibrate with 'c'
REQUIRED_HOLD_TIME = 2.0      # seconds to hold Namaste before effect starts

# Effect timing (servo at 90 + rainbow LEDs)
EFFECT_DURATION = 10.0        # seconds


# ----------------- SERIAL HELPERS -----------------
def open_serial():
    try:
        ser = serial.Serial(SERIAL_PORT, BAUD_RATE, timeout=0.1)
        time.sleep(2.0)  # give Arduino time to reset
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
    """
    Non-blocking read of any messages from Arduino.
    """
    if ser is None:
        return
    try:
        while ser.in_waiting:
            line = ser.readline().decode("utf-8", errors="ignore").strip()
            if line:
                print(f"[ARDUINO] {line}")
    except Exception as e:
        print(f"[WARN] Error reading serial: {e}")


# ----------------- POSE / OVERLAY HELPERS -----------------
def landmark_distance(p1, p2):
    return math.sqrt((p1.x - p2.x) ** 2 + (p1.y - p2.y) ** 2)


def compute_namaste_confidence(landmarks, pose_module):
    """
    ratio = wrist_dist / shoulder_dist
    cap ratio at 1.5
    confidence = (1.5 - ratio) / 1.5 -> [0,1]
    """
    lm = landmarks
    idx = pose_module.PoseLandmark

    left_wrist = lm[idx.LEFT_WRIST.value]
    right_wrist = lm[idx.RIGHT_WRIST.value]
    left_shoulder = lm[idx.LEFT_SHOULDER.value]
    right_shoulder = lm[idx.RIGHT_SHOULDER.value]

    wrist_dist = landmark_distance(left_wrist, right_wrist)
    shoulder_dist = landmark_distance(left_shoulder, right_shoulder)

    if shoulder_dist == 0:
        return 0.0

    ratio = wrist_dist / shoulder_dist
    ratio = min(ratio, 1.5)

    conf = (1.5 - ratio) / 1.5
    conf = max(0.0, min(1.0, conf))
    return conf


def draw_namaste_overlay(frame, landmarks, pose_module):
    """
    Draw:
      - Shoulder line
      - Target wrist positions (yellow circles)
    """
    h, w, _ = frame.shape
    lm = landmarks
    idx = pose_module.PoseLandmark

    left_shoulder = lm[idx.LEFT_SHOULDER.value]
    right_shoulder = lm[idx.RIGHT_SHOULDER.value]

    ls_px = (int(left_shoulder.x * w), int(left_shoulder.y * h))
    rs_px = (int(right_shoulder.x * w), int(right_shoulder.y * h))

    # Shoulder line
    cv2.line(frame, ls_px, rs_px, (0, 255, 255), 2)

    mid_x = (ls_px[0] + rs_px[0]) // 2
    mid_y = (ls_px[1] + rs_px[1]) // 2
    shoulder_width = math.dist(ls_px, rs_px)

    offset_y = int(0.3 * shoulder_width)
    offset_x = int(0.15 * shoulder_width)

    left_target = (mid_x - offset_x, mid_y + offset_y)
    right_target = (mid_x + offset_x, mid_y + offset_y)

    cv2.circle(frame, left_target, 10, (0, 255, 255), 2)
    cv2.circle(frame, right_target, 10, (0, 255, 255), 2)

    cv2.putText(
        frame,
        "Place hands on yellow circles (press 'c' to calibrate)",
        (10, h - 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (0, 255, 255),
        2,
    )


def draw_hold_progress(frame, progress, pose_triggered, hardware_busy, effect_time_left):
    """
    Draw progress bar + hardware status + remaining effect time (if busy).
    """
    h, w, _ = frame.shape

    bar_height = 20
    bar_margin = 20

    # Background bar
    cv2.rectangle(
        frame,
        (bar_margin, h - bar_margin - bar_height),
        (w - bar_margin, h - bar_margin),
        (50, 50, 50),
        -1,
    )

    filled_width = int((w - 2 * bar_margin) * progress)
    color = (0, 255, 0) if pose_triggered or progress >= 0.99 else (255, 0, 0)

    cv2.rectangle(
        frame,
        (bar_margin, h - bar_margin - bar_height),
        (bar_margin + filled_width, h - bar_margin),
        color,
        -1,
    )

    text = f"Hold Namaste: {progress * REQUIRED_HOLD_TIME:.1f}/{REQUIRED_HOLD_TIME:.1f}s"
    cv2.putText(
        frame,
        text,
        (bar_margin, h - bar_margin - bar_height - 10),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        2,
    )

    # Hardware status
    if hardware_busy:
        status_text = f"HARDWARE: BUSY ({effect_time_left:.1f}s left)"
        status_color = (0, 165, 255)
    else:
        status_text = "HARDWARE: READY"
        status_color = (0, 255, 0)

    cv2.putText(
        frame,
        status_text,
        (bar_margin, 60),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        status_color,
        2,
    )


# ----------------- MAIN LOOP -----------------
def main():
    global NAMASTE_THRESHOLD

    ser = open_serial()

    # Set hardware to default state at startup
    set_servo_angle(ser, 0)
    leds_red(ser)

    # MediaPipe Pose
    mp_drawing = mp.solutions.drawing_utils
    mp_pose = mp.solutions.pose

    pose = mp_pose.Pose(
        static_image_mode=False,
        model_complexity=1,
        enable_segmentation=False,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    # Camera
    cap = cv2.VideoCapture(VIDEO_DEVICE_INDEX)
    if not cap.isOpened():
        print(f"[ERROR] Cannot open camera index {VIDEO_DEVICE_INDEX}")
        return

    print("Press 'q' to quit, 'c' to calibrate Namaste threshold.")

    hold_start_time = None
    pose_triggered = False

    hardware_busy = False
    effect_start_time = None  # when we sent SERVO:90 + RAINBOW_ON

    while True:
        ret, frame = cap.read()
        if not ret:
            print("[ERROR] Failed to grab frame")
            break

        # Poll any serial messages (ack logs etc.)
        poll_serial(ser)

        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = pose.process(frame_rgb)

        namaste_conf = 0.0
        progress = 0.0

        now = time.monotonic()

        # Manage effect timing fully in Python
        effect_time_left = 0.0
        if hardware_busy and effect_start_time is not None:
            elapsed_effect = now - effect_start_time
            effect_time_left = max(0.0, EFFECT_DURATION - elapsed_effect)
            if elapsed_effect >= EFFECT_DURATION:
                # End of effect: reset hardware
                print("[INFO] Effect duration finished. Resetting servo & LEDs.")
                set_servo_angle(ser, 0)
                leds_red(ser)
                hardware_busy = False
                effect_start_time = None

        if results.pose_landmarks:
            # Draw skeleton
            mp_drawing.draw_landmarks(
                frame,
                results.pose_landmarks,
                mp_pose.POSE_CONNECTIONS,
                mp_drawing.DrawingSpec(color=(0, 255, 0), thickness=2, circle_radius=3),
                mp_drawing.DrawingSpec(color=(0, 0, 255), thickness=2, circle_radius=2),
            )

            # Compute confidence
            namaste_conf = compute_namaste_confidence(
                results.pose_landmarks.landmark,
                mp_pose,
            )

            # Overlay
            draw_namaste_overlay(frame, results.pose_landmarks.landmark, mp_pose)

            # Only detect / accumulate hold when hardware is READY
            if not hardware_busy:
                if namaste_conf >= NAMASTE_THRESHOLD:
                    if hold_start_time is None:
                        hold_start_time = now
                        pose_triggered = False

                    elapsed_hold = now - hold_start_time
                    progress = min(1.0, elapsed_hold / REQUIRED_HOLD_TIME)

                    if (elapsed_hold >= REQUIRED_HOLD_TIME) and not pose_triggered:
                        pose_triggered = True
                        hardware_busy = True
                        effect_start_time = now

                        print(">>> Namaste pose detected (starting effect)")
                        # Start effect: servo at 90, rainbow LEDs on
                        set_servo_angle(ser, 90)
                        leds_rainbow_on(ser)
                else:
                    # Pose lost; reset
                    hold_start_time = None
                    progress = 0.0
                    pose_triggered = False
            else:
                # While busy, no accumulation of progress
                hold_start_time = None
                progress = 0.0
                pose_triggered = False
        else:
            hold_start_time = None
            progress = 0.0
            pose_triggered = False

        # Confidence text + threshold
        cv2.putText(
            frame,
            f"Conf: {namaste_conf:.2f}  Thr: {NAMASTE_THRESHOLD:.2f}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 0, 255),
            2,
        )

        # Progress bar + HW status
        draw_hold_progress(frame, progress, pose_triggered, hardware_busy, effect_time_left)

        # Pose trigger indicator
        if pose_triggered:
            cv2.putText(
                frame,
                "Namaste detected! Effect started.",
                (10, 90),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                3,
            )

        cv2.imshow("Namaste + Python-controlled Arduino", frame)

        key = cv2.waitKey(1) & 0xFF

        # Calibration: press 'c' while in a good Namaste
        if key == ord("c") and results.pose_landmarks:
            new_thr = max(0.1, min(0.95, namaste_conf - 0.1))
            print(
                f"[CALIB] Current conf={namaste_conf:.2f}, "
                f"setting NAMASTE_THRESHOLD to {new_thr:.2f}"
            )
            NAMASTE_THRESHOLD = new_thr

        if key == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()
    pose.close()

    if ser is not None:
        leds_off(ser)
        set_servo_angle(ser, 0)
        ser.close()
        print("[INFO] Serial closed.")


if __name__ == "__main__":
    main()
