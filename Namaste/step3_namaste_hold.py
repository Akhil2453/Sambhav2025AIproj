import cv2
import math
import time
import mediapipe as mp


# ---------- Helpers ----------

def landmark_distance(p1, p2):
    return math.sqrt((p1.x - p2.x) ** 2 + (p1.y - p2.y) ** 2)


def compute_namaste_confidence(landmarks, pose_module):
    """
    New logic (same as last step):
      - ratio = wrist_dist / shoulder_dist
      - cap ratio at 1.5
      - confidence = (1.5 - ratio) / 1.5  -> maps [0,1.5] to [1,0]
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
    ratio = min(ratio, 1.5)  # cap at 1.5

    conf = (1.5 - ratio) / 1.5
    conf = max(0.0, min(1.0, conf))
    return conf


def draw_namaste_overlay(frame, landmarks, pose_module):
    """
    Draw:
      - Shoulder line
      - Target left/right wrist positions (yellow circles)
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


def draw_hold_progress(frame, progress, triggered, required_hold_time):
    """
    Draw a progress bar at the bottom of the frame:
      - progress: 0.0 to 1.0
      - triggered: whether the pose was held long enough
    """
    h, w, _ = frame.shape

    bar_height = 20
    bar_margin = 20

    # Background bar (grey)
    cv2.rectangle(
        frame,
        (bar_margin, h - bar_margin - bar_height),
        (w - bar_margin, h - bar_margin),
        (50, 50, 50),
        -1,
    )

    # Filled portion (green if almost done / triggered, else blue)
    filled_width = int((w - 2 * bar_margin) * progress)
    color = (0, 255, 0) if triggered or progress >= 0.99 else (255, 0, 0)

    cv2.rectangle(
        frame,
        (bar_margin, h - bar_margin - bar_height),
        (bar_margin + filled_width, h - bar_margin),
        color,
        -1,
    )

    # Text above bar
    text = f"Hold Namaste: {progress * required_hold_time:.1f}/{required_hold_time:.1f}s"
    cv2.putText(
        frame,
        text,
        (bar_margin, h - bar_margin - bar_height - 10),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        2,
    )


# ---------- Main ----------

def main():
    mp_drawing = mp.solutions.drawing_utils
    mp_pose = mp.solutions.pose

    pose = mp_pose.Pose(
        static_image_mode=False,
        model_complexity=1,
        enable_segmentation=False,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    cap = cv2.VideoCapture(1)
    if not cap.isOpened():
        print("Error: Cannot open camera")
        return

    print("Press 'Ctrl + C' to quit.")

    # --- Hold detection parameters ---
    NAMASTE_THRESHOLD = 0.7       # confidence must be >= this
    REQUIRED_HOLD_TIME = 2.0      # seconds to hold
    hold_start_time = None
    triggered = False

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Failed to grab frame")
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
                results.pose_landmarks.landmark, mp_pose
            )

            # Draw overlay
            draw_namaste_overlay(frame, results.pose_landmarks.landmark, mp_pose)

            # --- Hold logic ---
            now = time.time()

            if namaste_conf >= NAMASTE_THRESHOLD:
                # Start or continue timing
                if hold_start_time is None:
                    hold_start_time = now

                elapsed = now - hold_start_time
                progress = min(1.0, elapsed / REQUIRED_HOLD_TIME)

                if (elapsed >= REQUIRED_HOLD_TIME) and not triggered:
                    triggered = True
                    print(">>> Namaste TRIGGERED! (held long enough)")
            else:
                # Reset if pose lost
                hold_start_time = None
                progress = 0.0
                triggered = False
        else:
            # No pose detected at all
            hold_start_time = None
            progress = 0.0
            triggered = False

        # Confidence text
        cv2.putText(
            frame,
            f"Conf: {namaste_conf:.2f} (thr {NAMASTE_THRESHOLD:.2f})",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 0, 255),
            2,
        )

        # Draw hold progress bar
        draw_hold_progress(frame, progress, triggered, REQUIRED_HOLD_TIME)

        # Extra message when triggered
        if triggered:
            cv2.putText(
                frame,
                "Namaste detected!",
                (10, 70),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (0, 255, 0),
                3,
            )

        cv2.imshow("Namaste Hold Detection", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()
    pose.close()


if __name__ == "__main__":
    main()
