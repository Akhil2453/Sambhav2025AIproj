import cv2
import math
import mediapipe as mp


# ---------- Helper: distance between two landmarks (normalized coords) ----------
def landmark_distance(p1, p2):
    return math.sqrt((p1.x - p2.x) ** 2 + (p1.y - p2.y) ** 2)


# ---------- Helper: compute a simple "Namaste confidence" ----------
def compute_namaste_confidence(landmarks, pose_module):
    """
    landmarks: results.pose_landmarks.landmark
    pose_module: mp.solutions.pose

    Idea:
      - We look at:
          - LEFT_WRIST & RIGHT_WRIST
          - LEFT_SHOULDER & RIGHT_SHOULDER
      - Measure wrist distance and normalize it by shoulder distance.
      - When wrists are close together compared to shoulders => high confidence.
    """
    lm = landmarks
    idx = pose_module.PoseLandmark

    left_wrist = lm[idx.LEFT_WRIST.value]
    right_wrist = lm[idx.RIGHT_WRIST.value]
    left_shoulder = lm[idx.LEFT_SHOULDER.value]
    right_shoulder = lm[idx.RIGHT_SHOULDER.value]

    # Distances in normalized coordinate space (0–1)
    wrist_dist = landmark_distance(left_wrist, right_wrist)
    shoulder_dist = landmark_distance(left_shoulder, right_shoulder)

    if shoulder_dist == 0:
        return 0.0

    raw = 1.0 - (wrist_dist / shoulder_dist)

    # Clamp to [0, 1]
    conf = max(0.0, min(1.0, raw))

    return conf


def main():
    # --- Setup MediaPipe Pose ---
    mp_drawing = mp.solutions.drawing_utils
    mp_pose = mp.solutions.pose

    pose = mp_pose.Pose(
        static_image_mode=False,
        model_complexity=1,
        enable_segmentation=False,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    # --- Setup Camera ---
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

        # MediaPipe expects RGB
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # Run pose detection
        results = pose.process(frame_rgb)

        namaste_conf = 0.0

        if results.pose_landmarks:
            # Draw landmarks on the BGR frame
            mp_drawing.draw_landmarks(
                frame,
                results.pose_landmarks,
                mp_pose.POSE_CONNECTIONS,
                mp_drawing.DrawingSpec(color=(0, 255, 0), thickness=2, circle_radius=3),
                mp_drawing.DrawingSpec(color=(0, 0, 255), thickness=2, circle_radius=2),
            )

            # Compute "Namaste confidence"
            namaste_conf = compute_namaste_confidence(
                results.pose_landmarks.landmark,
                mp_pose,
            )

        # Put confidence text
        cv2.putText(
            frame,
            f"Namaste confidence: {namaste_conf:.2f}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 0, 255),
            2,
        )

        # Show frame
        cv2.imshow("MediaPipe Pose - Namaste Test", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()
    pose.close()


if __name__ == "__main__":
    main()
