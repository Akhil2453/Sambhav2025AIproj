import cv2
import math
import time
import mediapipe as mp
import serial

# ----------------- CONFIG -----------------
VIDEO_DEVICE_INDEX = 1        # your camera index
SERIAL_PORT = "COM5"          # <-- change this to your Arduino port
BAUD_RATE = 115200

NAMASTE_THRESHOLD = 0.7       # will be adjustable via calibration
REQUIRED_HOLD_TIME = 2.0      # seconds to hold Namaste before trigger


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


def send_trigger(ser):
    if ser is None:
        print("[INFO] TRIGGER (simulated, no serial)")
        return
    try:
        line = "TRIGGER\n".encode("utf-8")
        ser.write(line)
        ser.flush()
        print("[INFO] Sent TRIGGER to Arduino")
    except Exception as e:
        print(f"[ERROR] Failed to send TRIGGER: {e}")


def poll_serial(ser):
    """
    Read all available lines from Arduino, return a list of them.
    Non-blocking (uses timeout=0.1 in the serial object).
    """
    lines = []
    if ser is None:
        return lines
    try:
        while ser.in_waiting:
            line = ser.readline().decode("utf-8", errors="ignore").strip()
            if line:
                print(f"[ARDUINO] {line}")
                lines.append(line)
    except Exception as e:
        print(f"[WARN] Error while reading serial: {e}")
    return lines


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


def draw_hold_progress(frame, progress, pose_triggered, hardware_busy):
    """
    Draw progress bar + hardware status.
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
    status_text = "HARDWARE: BUSY" if hardware_busy else "HARDWARE: READY"
    status_color = (0, 165, 255) if hardware_busy else (0, 255, 0)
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

    # Serial
    ser = open_serial()
    hardware_busy = False  # True while 10s effect is active

    # MediaPipe
    mp_drawing = mp.solutions.drawing_utils
    mp_pose = mp.solutions.pose

    pose = mp_pose.Pose(
        static_image_mode=False,
        model_complexity=1,
        enable_segmentation=False,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    # Camera (index 1)
    cap = cv2.VideoCapture(VIDEO_DEVICE_INDEX)
    if not cap.isOpened():
        print(f"[ERROR] Cannot open camera index {VIDEO_DEVICE_INDEX}")
        return

    print("Press 'q' to quit, 'c' to calibrate Namaste threshold.")

    hold_start_time = None
    pose_triggered = False  # pose-based trigger this session

    while True:
        ret, frame = cap.read()
        if not ret:
            print("[ERROR] Failed to grab frame")
            break

        # --- Poll serial for any Arduino messages ---
        lines = poll_serial(ser)
        for line in lines:
            # When Arduino says the 10s period ended, mark hardware as ready
            if "Trigger period ended" in line:
                hardware_busy = False
                print("[INFO] Hardware period ended, READY for next trigger.")

        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = pose.process(frame_rgb)

        namaste_conf = 0.0
        progress = 0.0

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

            # Overlay (targets)
            draw_namaste_overlay(frame, results.pose_landmarks.landmark, mp_pose)

            # Hold logic only if hardware is READY
            now = time.time()
            if not hardware_busy:
                if namaste_conf >= NAMASTE_THRESHOLD:
                    if hold_start_time is None:
                        hold_start_time = now
                        pose_triggered = False  # new pose-hold session

                    elapsed = now - hold_start_time
                    progress = min(1.0, elapsed / REQUIRED_HOLD_TIME)

                    if (elapsed >= REQUIRED_HOLD_TIME) and not pose_triggered:
                        pose_triggered = True
                        hardware_busy = True
                        print(">>> Namaste pose detected (triggering Arduino)")
                        send_trigger(ser)
                else:
                    # Pose broke; reset timing & session flag
                    hold_start_time = None
                    progress = 0.0
                    pose_triggered = False
            else:
                # Hardware busy: we don't accumulate progress, just show 0
                hold_start_time = None
                progress = 0.0
                pose_triggered = False
        else:
            hold_start_time = None
            progress = 0.0
            pose_triggered = False

        # Confidence readout + current threshold
        cv2.putText(
            frame,
            f"Conf: {namaste_conf:.2f}  Thr: {NAMASTE_THRESHOLD:.2f}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 0, 255),
            2,
        )

        # Progress bar + hardware status
        draw_hold_progress(frame, progress, pose_triggered, hardware_busy)

        # Visual indicator when pose just triggered
        if pose_triggered:
            cv2.putText(
                frame,
                "Namaste detected! (Arduino triggered)",
                (10, 90),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                3,
            )

        cv2.imshow("Namaste + Arduino Integration (Calibratable)", frame)

        key = cv2.waitKey(1) & 0xFF

        # Calibration: press 'c' while holding a comfortable Namaste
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
        ser.close()
        print("[INFO] Serial closed.")


if __name__ == "__main__":
    main()
