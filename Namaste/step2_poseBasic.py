import cv2
import numpy as np

# --- Model files (must be in the same folder as this script) ---
PROTO_FILE = "pose_deploy_linevec.prototxt"
WEIGHTS_FILE = "pose_iter_440000.caffemodel"

# COCO model: 18 keypoints
N_POINTS = 18

# Indices for keypoints (COCO format)
# (We only need wrists and shoulders for a simple Namaste confidence)
RIGHT_WRIST = 4
LEFT_WRIST = 7
RIGHT_SHOULDER = 2
LEFT_SHOULDER = 5


def load_model():
    print("[INFO] Loading pose model...")
    net = cv2.dnn.readNetFromCaffe(PROTO_FILE, WEIGHTS_FILE)
    print("[INFO] Model loaded.")
    return net


def get_keypoints(frame, net, threshold=0.1):
    """
    Runs the pose network on the frame and returns a list of 18 points:
    - points[i] = (x, y) or None if that keypoint wasn't confidently detected.
    """
    h, w = frame.shape[:2]

    in_width = 368
    in_height = 368

    blob = cv2.dnn.blobFromImage(
        frame,
        1.0 / 255,
        (in_width, in_height),
        (0, 0, 0),
        swapRB=False,
        crop=False,
    )
    net.setInput(blob)
    out = net.forward()  # shape: (1, N_POINTS, H, W)

    H = out.shape[2]
    W = out.shape[3]

    points = []

    for i in range(N_POINTS):
        prob_map = out[0, i, :, :]  # heatmap for keypoint i
        _, prob, _, point = cv2.minMaxLoc(prob_map)

        x = int(w * point[0] / W)
        y = int(h * point[1] / H)

        if prob > threshold:
            points.append((x, y))
        else:
            points.append(None)

    return points


def compute_namaste_confidence(points):
    """
    Simple heuristic:
    - If wrists are close together relative to shoulder width -> high confidence.
    - If wrists are far apart or not detected -> low confidence.
    """
    lw = points[LEFT_WRIST]
    rw = points[RIGHT_WRIST]
    ls = points[LEFT_SHOULDER]
    rs = points[RIGHT_SHOULDER]

    if lw is None or rw is None or ls is None or rs is None:
        return 0.0

    def dist(p1, p2):
        return np.sqrt((p1[0] - p2[0]) ** 2 + (p1[1] - p2[1]) ** 2)

    wrist_dist = dist(lw, rw)
    shoulder_dist = dist(ls, rs)

    if shoulder_dist == 0:
        return 0.0

    raw = 1.0 - (wrist_dist / shoulder_dist)
    # Clamp to [0, 1]
    conf = max(0.0, min(1.0, raw))
    return conf


def main():
    net = load_model()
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

        points = get_keypoints(frame, net)
        confidence = compute_namaste_confidence(points)

        # Draw keypoints for debugging
        for p in points:
            if p is not None:
                cv2.circle(frame, p, 3, (0, 255, 0), -1)

        # Show confidence on screen
        cv2.putText(
            frame,
            f"Namaste confidence: {confidence:.2f}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 0, 255),
            2,
        )

        cv2.imshow("Pose + Namaste Confidence", frame)

        # Quit on 'q'
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
