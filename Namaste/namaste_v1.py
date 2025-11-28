import sys
import math
import time

import cv2
import mediapipe as mp
import serial

from PyQt5.QtCore import Qt, QTimer
from PyQt5.QtGui import QImage, QPixmap
from PyQt5.QtWidgets import QApplication, QMainWindow, QLabel, QWidget, QVBoxLayout


# ----------------- CONFIG -----------------
VIDEO_DEVICE_INDEX = 1            # your camera index
SERIAL_PORT = "COM5"              # <-- change to your Arduino port
BAUD_RATE = 115200

NAMASTE_THRESHOLD = 0.7           # can calibrate with 'C'
REQUIRED_HOLD_TIME = 2.0          # seconds to hold Namaste
EFFECT_DURATION = 10.0            # seconds of servo=90 + rainbow LEDs


# ----------------- SERIAL HELPER API -----------------
def open_serial():
    try:
        ser = serial.Serial(SERIAL_PORT, BAUD_RATE, timeout=0.1)
        time.sleep(2.0)  # Arduino auto-reset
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


# ----------------- POSE HELPERS -----------------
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
        "Place hands on yellow circles (press 'C' to calibrate)",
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


# ----------------- PYQT WINDOW -----------------
class NamasteKiosk(QMainWindow):
    def __init__(self):
        super().__init__()

        self.setWindowTitle("Namaste Kiosk")
        self.setWindowFlag(Qt.FramelessWindowHint)   # borderless
        self.showFullScreen()
        # Optionally hide cursor:
        # self.setCursor(Qt.BlankCursor)

        # --- Central UI: just a big label for video ---
        central = QWidget(self)
        layout = QVBoxLayout(central)
        self.video_label = QLabel("Starting camera...", self)
        self.video_label.setAlignment(Qt.AlignCenter)
        layout.addWidget(self.video_label)
        self.setCentralWidget(central)

        # --- State variables ---
        self.serial = open_serial()
        self.cap = cv2.VideoCapture(VIDEO_DEVICE_INDEX)
        if not self.cap.isOpened():
            self.video_label.setText(f"ERROR: Cannot open camera {VIDEO_DEVICE_INDEX}")
            print(f"[ERROR] Cannot open camera index {VIDEO_DEVICE_INDEX}")

        # Ensure default hardware state
        set_servo_angle(self.serial, 0)
        leds_red(self.serial)

        # MediaPipe Pose
        self.mp_drawing = mp.solutions.drawing_utils
        self.mp_pose = mp.solutions.pose
        self.pose = self.mp_pose.Pose(
            static_image_mode=False,
            model_complexity=1,
            enable_segmentation=False,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )

        # Namaste detection state
        self.namaste_threshold = NAMASTE_THRESHOLD
        self.hold_start_time = None
        self.pose_triggered = False

        # Effect state (fully controlled in Python)
        self.hardware_busy = False
        self.effect_start_time = None

        # Main timer to update frames (30–33 fps)
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.update_frame)
        self.timer.start(30)

        print("Kiosk controls: 'Esc' or 'Q' to quit, 'C' to calibrate threshold.")

    # --------- Key handling (Quit / Calibrate) ---------
    def keyPressEvent(self, event):
        if event.key() in (Qt.Key_Escape, Qt.Key_Q):
            self.close()
        elif event.key() == Qt.Key_C:
            # We'll handle calibration in update_frame using last confidence value
            # Just set a flag here if needed
            self._calibrate_requested = True
        else:
            super().keyPressEvent(event)

    # We'll store last confidence and landmarks to support 'C' calibration
    _last_confidence = 0.0
    _last_has_pose = False
    _calibrate_requested = False

    # --------- Main loop body (runs every ~30 ms) ---------
    def update_frame(self):
        # Poll any Arduino messages
        poll_serial(self.serial)

        if not self.cap.isOpened():
            return

        ret, frame = self.cap.read()
        if not ret:
            return

        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.pose.process(frame_rgb)

        namaste_conf = 0.0
        progress = 0.0

        now = time.monotonic()

        # Manage effect timing (servo=90 & rainbow) in Python
        effect_time_left = 0.0
        if self.hardware_busy and self.effect_start_time is not None:
            elapsed_effect = now - self.effect_start_time
            effect_time_left = max(0.0, EFFECT_DURATION - elapsed_effect)
            if elapsed_effect >= EFFECT_DURATION:
                print("[INFO] Effect duration finished. Resetting servo & LEDs.")
                set_servo_angle(self.serial, 0)
                leds_rainbow_off(self.serial)   # sets red in Arduino driver
                self.hardware_busy = False
                self.effect_start_time = None

        if results.pose_landmarks:
            # Draw pose skeleton
            self.mp_drawing.draw_landmarks(
                frame,
                results.pose_landmarks,
                self.mp_pose.POSE_CONNECTIONS,
                self.mp_drawing.DrawingSpec(
                    color=(0, 255, 0), thickness=2, circle_radius=3
                ),
                self.mp_drawing.DrawingSpec(
                    color=(0, 0, 255), thickness=2, circle_radius=2
                ),
            )

            # Compute confidence
            namaste_conf = compute_namaste_confidence(
                results.pose_landmarks.landmark, self.mp_pose
            )

            draw_namaste_overlay(frame, results.pose_landmarks.landmark, self.mp_pose)

            # Only accumulate if hardware is ready
            if not self.hardware_busy:
                if namaste_conf >= self.namaste_threshold:
                    if self.hold_start_time is None:
                        self.hold_start_time = now
                        self.pose_triggered = False

                    elapsed_hold = now - self.hold_start_time
                    progress = min(1.0, elapsed_hold / REQUIRED_HOLD_TIME)

                    if (elapsed_hold >= REQUIRED_HOLD_TIME) and not self.pose_triggered:
                        self.pose_triggered = True
                        self.hardware_busy = True
                        self.effect_start_time = now
                        print(">>> Namaste pose detected (starting effect)")
                        # Start effect: servo at 90, rainbow LEDs on
                        set_servo_angle(self.serial, 90)
                        leds_rainbow_on(self.serial)
                else:
                    self.hold_start_time = None
                    progress = 0.0
                    self.pose_triggered = False
            else:
                self.hold_start_time = None
                progress = 0.0
                self.pose_triggered = False

            self._last_has_pose = True
            self._last_confidence = namaste_conf
        else:
            self.hold_start_time = None
            progress = 0.0
            self.pose_triggered = False
            self._last_has_pose = False

        # Handle calibration request if 'C' was pressed
        if self._calibrate_requested:
            self._calibrate_requested = False
            if self._last_has_pose:
                new_thr = max(0.1, min(0.95, self._last_confidence - 0.1))
                print(
                    f"[CALIB] Current conf={self._last_confidence:.2f}, "
                    f"setting threshold to {new_thr:.2f}"
                )
                self.namaste_threshold = new_thr
            else:
                print("[CALIB] No pose detected; calibration skipped.")

        # Draw confidence text
        cv2.putText(
            frame,
            f"Conf: {namaste_conf:.2f}  Thr: {self.namaste_threshold:.2f}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 0, 255),
            2,
        )

        # Draw hold progress + hardware status
        draw_hold_progress(
            frame, progress, self.pose_triggered, self.hardware_busy, effect_time_left
        )

        # Pose trigger text
        if self.pose_triggered:
            cv2.putText(
                frame,
                "Namaste detected! Effect started.",
                (10, 90),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                3,
            )

        # Convert frame (BGR) -> RGB -> QImage -> QLabel
        frame_rgb_display = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w, ch = frame_rgb_display.shape
        bytes_per_line = ch * w
        qimg = QImage(
            frame_rgb_display.data, w, h, bytes_per_line, QImage.Format_RGB888
        )
        self.video_label.setPixmap(QPixmap.fromImage(qimg))

    # --------- Clean up on close ---------
    def closeEvent(self, event):
        print("[INFO] Shutting down kiosk...")
        if self.serial is not None:
            leds_off(self.serial)
            set_servo_angle(self.serial, 0)
            self.serial.close()
            print("[INFO] Serial closed.")
        if self.cap.isOpened():
            self.cap.release()
        self.pose.close()
        cv2.destroyAllWindows()
        event.accept()


# ----------------- MAIN ENTRY -----------------
def main():
    app = QApplication(sys.argv)
    window = NamasteKiosk()
    window.show()  # already fullscreen
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
