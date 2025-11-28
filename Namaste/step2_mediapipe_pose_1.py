import cv2
import math
import mediapipe as mp


# ---------- Helpers ----------

def landmark_distance(p1, p2):
    return math.sqrt((p1.x - p2.x) ** 2 + (p1.y - p2.y) ** 2)


def compute_namaste_confidence(landmarks, pose_module):
    """
    landmarks: results.pose_landmarks.landmark
    pose_module: mp.solutions.pose

    New logic:
      - wrist_dist / shoulder_dist = ratio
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
    Draw a live overlay showing:
      - shoulder line
      - target left/right wrist positions (yellow circles)
    so the user knows where to place their hands.
    """
    h, w, _ = frame.shape
    lm = landmarks
    idx = pose_module.PoseLandmark

    left_shoulder = lm[idx.LEFT_SHOULDER.value]
    right_shoulder = lm[idx.RIGHT_SHOULDER.value]

    # Convert normalized [0,1] coords to pixel coords
    ls_px = (int(left_shoulder.x * w), int(left_shoulder.y * h))
    rs_px = (int(right_shoulder.x * w), int(right_shoulder.y * h))

    # Draw shoulder line
    cv2.line(frame, ls_px, rs_px, (0, 255, 255), 2)

    # Shoulder midpoint + width
    mid_x = (ls_px[0] + rs_px[0]) // 2
    mid_y = (ls_px[1] + rs_px[1]) // 2
    shoulder_width = math.dist(ls_px, rs_px)

    # Target wrist positions:
    # slightly below the shoulders and slightly inwards
    offset_y = int(0.3 * shoulder_width)
    offset_x = int(0.15 * shoulder_width)

    left_target = (mid_x - offset_x, mid_y + offset_y)
    right_target = (mid_x + offset_x, mid_y + offset_y)

    # Draw target circles
    cv2.circle(frame, left_target, 10, (0, 255, 255), 2)
    cv2.circle(frame, right_target, 10, (0, 255, 255), 2)

    # Optional: small text hint
    cv2.putText(
        frame,
        "Place hands on yellow circles",
        (10, h - 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 255),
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

    print("Press 'q' to quit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Failed to grab frame")
            break

        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = pose.process(frame_rgb)

        namaste_conf = 0.0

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

            # Draw overlay based on your shoulders
            draw_namaste_overlay(frame, results.pose_landmarks.landmark, mp_pose)

        # Show confidence
        cv2.putText(
            frame,
            f"Namaste confidence: {namaste_conf:.2f}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 0, 255),
            2,
        )

        cv2.imshow("MediaPipe Pose - Namaste with Overlay", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()
    pose.close()


if __name__ == "__main__":
    main()
