import cv2
import math
import time
import mediapipe as mp
import serial

# ----------------- CONFIG -----------------
VIDEO_DEVICE_INDEX = 1     # your camera index
SERIAL_PORT = "COM5"       # <-- change this to your Arduino port (e.g. COM3, COM7...)
BAUD_RATE = 115200

NAMASTE_THRESHOLD = 0.7    # confidence needed to start timing
REQUIRED_HOLD_TIME = 2.0   # seconds of steady Namaste to trigger Arduino


# ----------------- SERIAL HELPERS -----------------
def open_serial():
    try:
        ser = serial.Serial(SERIAL_PORT, BAUD_RATE, timeout=1)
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


# ----------------- POSE / OVERLAY HELPERS -----------------
def landmark_distance(p1, p2):
    return math.sqrt((p1.x - p2.x) ** 2 + (p1.y - p2.y) ** 2)


def compute_namaste_confidence(landmarks, pose_module):
    """
    Same as before:
      - ratio = wrist_dist / shoulder_dist
      - cap ratio at 1.5
      - confidence = (1.5 - ratio) / 1.5 -> [0,1]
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
        "Place hands on yellow circles",
        (10, h - 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 255),
        2,
    )


def draw_hold_progress(frame, progress, pose_triggered):
    """
    Draw progress bar for Namaste hold time.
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


# ----------------- MAIN LOOP -----------------
def main():
    # Serial
    ser = open_serial()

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

    # Camera (note: index 1)
    cap = cv2.VideoCapture(VIDEO_DEVICE_INDEX)
    if not cap.isOpened():
        print(f"[ERROR] Cannot open camera index {VIDEO_DEVICE_INDEX}")
        return

    print("Press 'q' to quit.")

    hold_start_time = None
    pose_triggered = False  # has this pose session completed & triggered Arduino?

    while True:
        ret, frame = cap.read()
        if not ret:
            print("[ERROR] Failed to grab frame")
            break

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

            # Overlay (shoulders + targets)
            draw_namaste_overlay(frame, results.pose_landmarks.landmark, mp_pose)

            # Hold logic
            now = time.time()
            if namaste_conf >= NAMASTE_THRESHOLD:
                if hold_start_time is None:
                    hold_start_time = now
                    pose_triggered = False  # new session, reset

                elapsed = now - hold_start_time
                progress = min(1.0, elapsed / REQUIRED_HOLD_TIME)

                if (elapsed >= REQUIRED_HOLD_TIME) and not pose_triggered:
                    pose_triggered = True
                    print(">>> Namaste pose detected (will TRIGGER Arduino)")
                    send_trigger(ser)
            else:
                # Pose broke; reset timing & session flag
                hold_start_time = None
                progress = 0.0
                pose_triggered = False
        else:
            # No pose at all
            hold_start_time = None
            progress = 0.0
            pose_triggered = False

        # Confidence readout
        cv2.putText(
            frame,
            f"Conf: {namaste_conf:.2f} (thr {NAMASTE_THRESHOLD:.2f})",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 0, 255),
            2,
        )

        # Progress bar
        draw_hold_progress(frame, progress, pose_triggered)

        # Visual “Namaste detected” indicator
        if pose_triggered:
            cv2.putText(
                frame,
                "Namaste detected! (Arduino triggered)",
                (10, 70),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                3,
            )

        cv2.imshow("Namaste + Arduino Integration", frame)

        key = cv2.waitKey(1) & 0xFF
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
