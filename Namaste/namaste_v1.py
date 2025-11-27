import sys
import math
import time

import cv2
import mediapipe as mp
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

# ---------------- Configuration ---------------- #

SERIAL_PORT = "COM5"         # 👉 Change this to your Arduino port
SERIAL_BAUDRATE = 9600
SERIAL_TIMEOUT = 1

CAMERA_INDEX = 0              # Default webcam
POSE_THRESHOLD = 0.5
REQUIRED_HOLD_TIME = 3.0      # Seconds of stable pose
COUNTDOWN_DURATION_MS = 3000  # Progress bar duration once pose is stable
COUNTDOWN_STEP_MS = 30

LEFT_IMAGE_PATH = "namaste1.png"
RIGHT_IMAGE_PATH = "namaste2.png"
VIDEO_PATH = "gates.mp4"


class PoseDetectionThread(QThread):
    """
    Background thread:
      - Reads frames from camera
      - Runs MediaPipe Pose
      - Computes 'Namaste' confidence
      - Sends serial command to Arduino when pose is held long enough
    """

    confidence_update = pyqtSignal(float)
    pose_detected = pyqtSignal()

    def __init__(self, parent=None):
        super().__init__(parent)

        # ---------- Serial (Arduino) ----------
        try:
            self.ser = serial.Serial(
                SERIAL_PORT,
                SERIAL_BAUDRATE,
                timeout=SERIAL_TIMEOUT,
            )
            print(f"[INFO] Connected to Arduino on {SERIAL_PORT}")
        except Exception as e:
            self.ser = None
            print("[WARN] Could not connect to Arduino. Continuing without serial.")
            print("       Error:", e)

        # ---------- MediaPipe Pose ----------
        self.mp_drawing = mp.solutions.drawing_utils
        self.mp_pose = mp.solutions.pose

        self.pose = self.mp_pose.Pose(
            static_image_mode=False,
            model_complexity=1,
            enable_segmentation=False,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )

        # ---------- Camera ----------
        self.cap = cv2.VideoCapture(CAMERA_INDEX)
        if not self.cap.isOpened():
            print("[ERROR] Could not open camera. Check CAMERA_INDEX.")
        else:
            print("[INFO] Camera opened successfully.")

        self.THRESHOLD = POSE_THRESHOLD
        self.REQUIRED_HOLD_TIME = REQUIRED_HOLD_TIME

        self.pose_hold_start = None
        self.led_on = False
        self.running = True

    # ---------- Helper methods ----------

    @staticmethod
    def distance_2d(point1, point2):
        return math.sqrt((point1.x - point2.x) ** 2 + (point1.y - point2.y) ** 2)

    def compute_namaste_confidence(self, landmarks):
        """
        Simple 'Namaste' heuristic:
        - Compute distance between wrists
        - Normalise by shoulder width
        - Invert so that smaller wrist distance => higher confidence
        """
        left_wrist = landmarks[self.mp_pose.PoseLandmark.LEFT_WRIST.value]
        right_wrist = landmarks[self.mp_pose.PoseLandmark.RIGHT_WRIST.value]

        left_shoulder = landmarks[self.mp_pose.PoseLandmark.LEFT_SHOULDER.value]
        right_shoulder = landmarks[self.mp_pose.PoseLandmark.RIGHT_SHOULDER.value]

        dist_wrists = self.distance_2d(left_wrist, right_wrist)
        dist_shoulders = self.distance_2d(left_shoulder, right_shoulder)

        if dist_shoulders == 0:
            return 0.0

        raw_conf = 1.0 - (dist_wrists / dist_shoulders)
        # Clamp to [0, 1]
        return max(0.0, min(1.0, raw_conf))

    # ---------- Main thread loop ----------

    def run(self):
        while self.running:
            ret, frame = self.cap.read()
            if not ret:
                # Small sleep to avoid busy loop if camera fails
                time.sleep(0.01)
                continue

            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = self.pose.process(frame_rgb)

            if results.pose_landmarks and results.pose_landmarks.landmark:
                landmarks = results.pose_landmarks.landmark
                confidence = self.compute_namaste_confidence(landmarks)

                # Small boost if already above threshold
                if confidence > self.THRESHOLD:
                    confidence += 0.2
                confidence = min(confidence, 1.0)

                # Emit to UI
                self.confidence_update.emit(confidence)

                # Track pose hold time
                if confidence > self.THRESHOLD:
                    if self.pose_hold_start is None:
                        self.pose_hold_start = time.time()
                else:
                    self.pose_hold_start = None

                # Trigger once pose is held long enough
                if self.pose_hold_start is not None and not self.led_on:
                    hold_duration = time.time() - self.pose_hold_start
                    if hold_duration >= self.REQUIRED_HOLD_TIME:
                        print("[INFO] Namaste pose held long enough, triggering actions")
                        if self.ser:
                            try:
                                self.ser.write(b"1")
                            except Exception as e:
                                print("[WARN] Failed to write to Arduino:", e)
                        self.led_on = True
                        self.pose_detected.emit()
            else:
                self.confidence_update.emit(0.0)

            # Very small wait to keep UI responsive
            cv2.waitKey(1)

        # Cleanup
        if self.cap.isOpened():
            self.cap.release()
        self.pose.close()
        if self.ser:
            try:
                self.ser.close()
            except Exception:
                pass

    def stop(self):
        self.running = False
        self.quit()
        self.wait()


class NamasteUI(QMainWindow):
    """
    Full-screen PyQt5 UI:

      Page 1: Instructions + images + confidence + progress bar
      Page 2: Plays a video once pose & countdown are complete
    """

    def __init__(self):
        super().__init__()

        self.setWindowTitle("Namaste Pose Detection")
        self.showFullScreen()

        self.current_confidence = 0.0

        self.stacked_widget = QStackedWidget()
        self.setCentralWidget(self.stacked_widget)

        # ---------- Detection Page ----------
        self.detection_page = QWidget()
        detection_layout = QVBoxLayout()
        detection_layout.setContentsMargins(40, 40, 40, 40)
        detection_layout.setSpacing(20)
        self.detection_page.setLayout(detection_layout)

        # Instruction label
        self.instruction_label = QLabel("Do Namaste pose for 3 seconds")
        font_instr = QFont()
        font_instr.setPointSize(24)
        font_instr.setBold(True)
        self.instruction_label.setFont(font_instr)
        self.instruction_label.setAlignment(Qt.AlignCenter)
        detection_layout.addWidget(self.instruction_label)

        # Middle section with left image, center controls, right image
        middle_layout = QHBoxLayout()
        middle_layout.setSpacing(40)
        detection_layout.addLayout(middle_layout)

        # Left image
        left_layout = QVBoxLayout()
        left_layout.setAlignment(Qt.AlignVCenter)
        self.image_label_left = QLabel()
        left_pixmap = QPixmap(LEFT_IMAGE_PATH)
        if not left_pixmap.isNull():
            self.image_label_left.setPixmap(
                left_pixmap.scaled(
                    800,
                    800,
                    Qt.KeepAspectRatio,
                    Qt.SmoothTransformation,
                )
            )
        self.image_label_left.setAlignment(Qt.AlignCenter)
        left_layout.addWidget(self.image_label_left)
        middle_layout.addLayout(left_layout, 1)

        # Center controls
        center_layout = QVBoxLayout()
        center_layout.setAlignment(Qt.AlignCenter)
        center_layout.addSpacing(300)

        self.start_button = QPushButton("Start")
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
        right_pixmap = QPixmap(RIGHT_IMAGE_PATH)
        if not right_pixmap.isNull():
            self.image_label_right.setPixmap(
                right_pixmap.scaled(
                    800,
                    800,
                    Qt.KeepAspectRatio,
                    Qt.SmoothTransformation,
                )
            )
        self.image_label_right.setAlignment(Qt.AlignCenter)
        right_layout.addWidget(self.image_label_right)
        middle_layout.addLayout(right_layout, 1)

        # Progress bar (pose countdown)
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

        # ---------- Video Page ----------
        self.video_page = QWidget()
        video_layout = QVBoxLayout()
        video_layout.setContentsMargins(0, 0, 0, 0)
        video_layout.setSpacing(0)
        self.video_page.setLayout(video_layout)

        self.video_widget = QVideoWidget()
        video_layout.addWidget(self.video_widget)

        self.media_player = QMediaPlayer(None, QMediaPlayer.VideoSurface)
        self.media_player.setVideoOutput(self.video_widget)
        self.media_player.setMedia(QMediaContent(QUrl.fromLocalFile(VIDEO_PATH)))
        self.media_player.error.connect(self.handle_error)
        self.media_player.mediaStatusChanged.connect(self.handle_media_status)

        self.stacked_widget.addWidget(self.video_page)

        # ---------- Timers & Threads ----------
        self.countdown_timer = QTimer()
        self.countdown_timer.timeout.connect(self.update_countdown)
        self.countdown_duration = COUNTDOWN_DURATION_MS
        self.countdown_step = COUNTDOWN_STEP_MS
        self.progress_value = 0

        self.pose_thread = PoseDetectionThread()
        self.pose_thread.confidence_update.connect(self.update_confidence)
        self.pose_thread.pose_detected.connect(self.handle_pose_detected)
        self.pose_thread.start()

        self.show()

    # ---------- Pose / countdown handling ----------

    def start_countdown(self):
        if self.countdown_timer.isActive():
            return
        self.progress_bar.setValue(0)
        self.progress_value = 0
        self.countdown_timer.start(self.countdown_step)

    def update_countdown(self):
        # Require strong confidence to keep counting
        if self.current_confidence < 0.8:
            self.progress_value = 0
            self.progress_bar.setValue(0)
            return

        step_percent = (self.countdown_step / self.countdown_duration) * 100
        self.progress_value += step_percent

        if self.progress_value >= 100:
            self.progress_bar.setValue(100)
            self.countdown_timer.stop()
            print("[INFO] Countdown complete, switching to video playback")
            self.play_video()
        else:
            self.progress_bar.setValue(int(self.progress_value))

    def update_confidence(self, value: float):
        self.current_confidence = value
        self.confidence_label.setText(f"Confidence: {value:.2f}")

    def handle_pose_detected(self):
        print("[INFO] Pose detected, starting countdown")
        self.start_countdown()

    # ---------- Video handling ----------

    def play_video(self):
        # Ensure Arduino output is ON when video starts
        if self.pose_thread.ser:
            try:
                self.pose_thread.ser.write(b"1")
            except Exception as e:
                print("[WARN] Failed to write to Arduino:", e)
        self.stacked_widget.setCurrentWidget(self.video_page)
        self.media_player.play()

    def handle_media_status(self, status):
        if status == QMediaPlayer.EndOfMedia:
            print("[INFO] Video playback finished")
            self.media_player.stop()
            self.progress_value = 0
            self.progress_bar.setValue(0)

            # Turn OFF Arduino output
            if self.pose_thread.ser:
                try:
                    self.pose_thread.ser.write(b"0")
                except Exception as e:
                    print("[WARN] Failed to write to Arduino:", e)

            self.stacked_widget.setCurrentWidget(self.detection_page)

    def handle_error(self, error):
        print("[ERROR] Media player error:", self.media_player.errorString())

    # ---------- Qt overrides ----------

    def closeEvent(self, event):
        # stop background thread cleanly
        self.pose_thread.stop()
        event.accept()


if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = NamasteUI()
    sys.exit(app.exec_())
