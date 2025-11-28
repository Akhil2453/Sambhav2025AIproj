import cv2

def main():
    cap = cv2.VideoCapture(1)

    if not cap.isOpened():
        print("Error: Cannot open camera")
        return

    print("Press 'q' to quit the window.")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Failed to grab frame")
            break

        cv2.imshow("Webcam Test", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
