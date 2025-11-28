import sys
import cv2
import mediapipe as mp
import math
import time
import serial

from PyQt5.QtWidgets import (
    QApplication,
    QMainWindow,
    QWidget,
    QHBoxLayout,
    QVBoxLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QStackedWidget,
)
from PyQt5.QtGui import QPixmap, QFont
from PyQt5.QtCore import Qt, QTimer, QThread, pyqtSignal, QUrl
from PyQt5.QtMultimedia import QMediaPlayer, QMediaContent
from PyQt5.QtMultimediaWidgets import QVideoWidget

# ----------------- SERIAL CONFIG -----------------
SERIAL_PORT = "COM5"   # <--- change to your actual Arduino port
BAUD_RATE = 115200      # must match your Arduino driver sketch

# Effect: how long servo stays at 90° + rainbow LEDs
EFFECT_DURATION_MS = 10_000  # 10 seconds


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


# ----------------- POSE THREAD -----------------
class PoseDetectionThread(QThread):
    confidence_update = pyqtSignal(float)
    pose_detected = pyqtSignal()   # emitted when Namaste held long enough

    def __init__(self, parent=None):
        super().__init__(parent)

        # MediaPipe Pose setup
        self.mp_drawing = mp.solutions.drawing_utils
        self.mp_pose = mp.solutions.pose

        self.pose = self.mp_pose.Pose(
            static_image_mode=False,
            model_complexity=1,
            enable_segmentation=False,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )

        # Camera
        self.cap = cv2.VideoCapture(0)

        # Detection parameters
        self.THRESHOLD = 0.5
        self.REQUIRED_HOLD_TIME = 3.0  # seconds
        self.pose_hold_start = None

        self.running = True

    def distance_2d(self, point1, point2):
        return math.sqrt((point1.x - point2.x) ** 2 + (point1.y - point2.y) ** 2)

    def compute_namaste_confidence(self, landmarks):
        # Simple "hands together" metric, as in your original file
        left_wrist = landmarks[self.mp_pose.PoseLandmark.LEFT_WRIST.value]
        right_wrist = landmarks[self.mp_pose.PoseLandmark.RIGHT_WRIST.value]

        left_shoulder = landmarks[self.mp_pose.PoseLandmark.LEFT_SHOULDER.value]
        right_shoulder = landmarks[self.mp_pose.PoseLandmark.RIGHT_SHOULDER.value]

        dist_wrists = self.distance_2d(left_wrist, right_wrist)
        dist_shoulders = self.distance_2d(left_shoulder, right_shoulder)

        if dist_shoulders == 0:
            return 0.0

        raw_conf = 1.0 - (dist_wrists / dist_shoulders)
        return max(0.0, min(1.0, raw_conf))

    def run(self):
        while self.running:
            ret, frame = self.cap.read()
            if not ret:
                continue

            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = self.pose.process(frame_rgb)

            if results.pose_landmarks and results.pose_landmarks.landmark:
                landmarks = results.pose_landmarks.landmark
                confidence = self.compute_namaste_confidence(landmarks)

                # same "boost" behaviour as your original
                if confidence > self.THRESHOLD:
                    confidence += 0.2
                confidence = min(confidence, 1.0)

                self.confidence_update.emit(confidence)

                # Hold detection
                if confidence > self.THRESHOLD:
                    if self.pose_hold_start is None:
                        self.pose_hold_start = time.time()
                else:
                    self.pose_hold_start = None

                if self.pose_hold_start is not None:
                    hold_duration = time.time() - self.pose_hold_start
                    if hold_duration >= self.REQUIRED_HOLD_TIME:
                        print("Namaste Pose held for 3 seconds! Triggering actions.")
                        self.pose_hold_start = None  # prevent repeated triggers
                        self.pose_detected.emit()
            else:
                self.confidence_update.emit(0.0)

            cv2.waitKey(1)

        self.cap.release()
        self.pose.close()

    def stop(self):
        self.running = False
        self.quit()
        self.wait()


# ----------------- MAIN UI -----------------
class NamasteUI(QMainWindow):
    def __init__(self):
        super().__init__()

        self.setWindowTitle("Namaste Pose Detection")
        self.showFullScreen()
        self.current_confidence = 0.0

        # ---- Serial / hardware ----
        self.ser = open_serial()
        # Set a safe default state
        set_servo_angle(self.ser, 0)
        leds_red(self.ser)

        # ---- Stacked pages ----
        self.stacked_widget = QStackedWidget()
        self.setCentralWidget(self.stacked_widget)

        # Detection page (original UI)
        self.detection_page = QWidget()
        detection_layout = QVBoxLayout()
        detection_layout.setContentsMargins(40, 40, 40, 40)
        detection_layout.setSpacing(20)
        self.detection_page.setLayout(detection_layout)

        # Instruction label
        self.instruction_label = QLabel("Do namaste pose for 3 seconds")
        font_instr = QFont()
        font_instr.setPointSize(24)
        font_instr.setBold(True)
        self.instruction_label.setFont(font_instr)
        self.instruction_label.setAlignment(Qt.AlignCenter)
        detection_layout.addWidget(self.instruction_label)

        # Middle layout: left image, center controls, right image
        middle_layout = QHBoxLayout()
        middle_layout.setSpacing(40)
        detection_layout.addLayout(middle_layout)

        # Left image
        left_layout = QVBoxLayout()
        left_layout.setAlignment(Qt.AlignVCenter)
        self.image_label_left = QLabel()
        pixmap_left = QPixmap("namaste1.png")
        self.image_label_left.setPixmap(
            pixmap_left.scaled(800, 800, Qt.KeepAspectRatio, Qt.SmoothTransformation)
        )
        self.image_label_left.setAlignment(Qt.AlignCenter)
        left_layout.addWidget(self.image_label_left)
        middle_layout.addLayout(left_layout, 1)

        # Center: Start button, confidence label
        center_layout = QVBoxLayout()
        center_layout.addSpacing(300)
        center_layout.setAlignment(Qt.AlignCenter)

        self.start_button = QPushButton("Start ")
        self.start_button.setFixedSize(250, 60)
        font_button = QFont("Arial", 16, QFont.Bold)
        self.start_button.setFont(font_button)
        self.start_button.setStyleSheet(
            """
            QPushButton {
                background-color: #4CAF50;
                color: white;
                border: none;
                border-radius: 30px;
                padding: 10px 20px;
            }
            QPushButton:hover {
                background-color: #45a049;
            }
            QPushButton:pressed {
                background-color: #388e3c;
            }
        """
        )
        self.start_button.clicked.connect(self.start_countdown)
        center_layout.addWidget(self.start_button)

        center_layout.addSpacing(300)

        self.confidence_label = QLabel("Confidence: 0.00")
        font_conf = QFont()
        font_conf.setPointSize(14)
        self.confidence_label.setFont(font_conf)
        self.confidence_label.setAlignment(Qt.AlignCenter)
        center_layout.addWidget(self.confidence_label)

        middle_layout.addLayout(center_layout, 1)

        # Right image
        right_layout = QVBoxLayout()
        right_layout.setAlignment(Qt.AlignVCenter)
        self.image_label_right = QLabel()
        pixmap_right = QPixmap("namaste2.png")
        self.image_label_right.setPixmap(
            pixmap_right.scaled(800, 800, Qt.KeepAspectRatio, Qt.SmoothTransformation)
        )
        self.image_label_right.setAlignment(Qt.AlignCenter)
        right_layout.addWidget(self.image_label_right)
        middle_layout.addLayout(right_layout, 1)

        # Progress bar
        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_bar.setTextVisible(True)
        self.progress_bar.setFixedHeight(30)
        self.progress_bar.setStyleSheet(
            """
            QProgressBar {
                border: 2px solid #2196F3;
                border-radius: 5px;
                text-align: center;
                background-color: #E3F2FD;
            }
            QProgressBar::chunk {
                background-color: #64B5F6;
                width: 20px;
            }
        """
        )
        detection_layout.addWidget(self.progress_bar)

        self.stacked_widget.addWidget(self.detection_page)

        # Video page (unchanged layout)
        self.video_page = QWidget()
        video_layout = QVBoxLayout()
        video_layout.setContentsMargins(0, 0, 0, 0)
        video_layout.setSpacing(0)
        self.video_page.setLayout(video_layout)

        self.video_widget = QVideoWidget()
        video_layout.addWidget(self.video_widget)

        self.media_player = QMediaPlayer(None, QMediaPlayer.VideoSurface)
        self.media_player.setVideoOutput(self.video_widget)
        self.media_player.setMedia(QMediaContent(QUrl.fromLocalFile("gates.mp4")))
        self.media_player.error.connect(self.handle_error)
        self.media_player.mediaStatusChanged.connect(self.handle_media_status)

        self.stacked_widget.addWidget(self.video_page)

        # Countdown timer
        self.countdown_timer = QTimer()
        self.countdown_timer.timeout.connect(self.update_countdown)
        self.countdown_duration = 3000  # 3 seconds
        self.countdown_step = 30        # ms per tick
        self.progress_value = 0

        # Effect timer (for servo + LEDs)
        self.effect_timer = QTimer()
        self.effect_timer.setSingleShot(True)
        self.effect_timer.timeout.connect(self.stop_effect)
        self.effect_active = False

        # Pose detection thread
        self.pose_thread = PoseDetectionThread()
        self.pose_thread.confidence_update.connect(self.update_confidence)
        self.pose_thread.pose_detected.connect(self.handle_pose_detected)
        self.pose_thread.start()

        self.show()

    # ---------- Hardware effect control ----------
    def start_effect(self):
        """Start servo 90° + rainbow LEDs for EFFECT_DURATION_MS."""
        if self.effect_active:
            return
        print("[EFFECT] Starting servo + LED effect.")
        set_servo_angle(self.ser, 90)
        leds_rainbow_on(self.ser)
        self.effect_active = True
        self.effect_timer.start(EFFECT_DURATION_MS)

    def stop_effect(self):
        """Reset servo + LEDs to safe default (0°, red)."""
        print("[EFFECT] Stopping effect, resetting servo & LEDs.")
        set_servo_angle(self.ser, 0)
        leds_rainbow_off(self.ser)  # driver will set strip back to red
        self.effect_active = False

    # ---------- Countdown / UI logic ----------
    def start_countdown(self):
        if self.countdown_timer.isActive():
            return
        self.progress_bar.setValue(0)
        self.progress_value = 0
        self.countdown_timer.start(self.countdown_step)

    def update_countdown(self):
        # Require a strong pose during countdown
        if self.current_confidence < 0.8:
            self.progress_value = 0
            self.progress_bar.setValue(0)
            return

        step_percent = (self.countdown_step / self.countdown_duration) * 100
        self.progress_value += step_percent

        if self.progress_value >= 100:
            self.progress_bar.setValue(100)
            self.countdown_timer.stop()
            print("Countdown complete. Switching to video playback.")
            self.play_video()
        else:
            self.progress_bar.setValue(int(self.progress_value))

    def update_confidence(self, value: float):
        self.current_confidence = value
        self.confidence_label.setText(f"Confidence: {value:.2f}")

    def handle_pose_detected(self):
        print("Pose detected. Starting countdown and effect.")
        self.start_effect()      # start servo + LEDs
        self.start_countdown()   # start the progress bar

    def play_video(self):
        self.stacked_widget.setCurrentWidget(self.video_page)
        self.media_player.play()

    def handle_media_status(self, status):
        if status == QMediaPlayer.EndOfMedia:
            print("Video playback finished.")
            self.media_player.stop()
            self.progress_value = 0
            self.progress_bar.setValue(0)
            # ensure hardware is reset (even if effect timer already did)
            if self.effect_active:
                self.stop_effect()
            self.stacked_widget.setCurrentWidget(self.detection_page)

    def handle_error(self, error):
        print("Media player error:", self.media_player.errorString())

    def log_media_status(self, status):
        print("Media status changed:", status)

    def closeEvent(self, event):
        print("[INFO] Closing application...")
        self.pose_thread.stop()
        # Reset hardware to safe defaults
        if self.ser is not None:
            leds_off(self.ser)
            set_servo_angle(self.ser, 0)
            self.ser.close()
            print("[INFO] Serial closed.")
        event.accept()


if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = NamasteUI()
    sys.exit(app.exec_())
