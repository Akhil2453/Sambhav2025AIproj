import time
import serial

# --------- CONFIG ---------
PORT = "COM5"      # <-- change this to your Arduino's port, e.g. COM3, COM7, etc.
BAUD_RATE = 115200


def send_command(ser, cmd: str):
    """
    Send a line-based command like "TRIGGER" or "RESET" to Arduino.
    """
    line = (cmd + "\n").encode("utf-8")
    ser.write(line)
    ser.flush()
    print(f"Sent: {cmd}")


def read_available_lines(ser):
    """
    Read and print any lines Arduino sent back.
    """
    while ser.in_waiting:
        line = ser.readline().decode("utf-8", errors="ignore").strip()
        if line:
            print(f"[ARDUINO] {line}")


def main():
    print(f"Opening serial port {PORT} at {BAUD_RATE}...")
    ser = serial.Serial(PORT, BAUD_RATE, timeout=1)

    # Give Arduino time to reset after serial connection
    time.sleep(2.0)
    print("Connected. Reading initial lines...")
    read_available_lines(ser)

    # 1) Trigger the effect
    send_command(ser, "TRIGGER")

    start = time.time()
    while time.time() - start < 15:  # observe for 15 seconds
        read_available_lines(ser)
        time.sleep(0.1)

    # 2) Optionally send a manual RESET (not really needed; it auto-resets after 10s)
    send_command(ser, "RESET")
    time.sleep(1.0)
    read_available_lines(ser)

    ser.close()
    print("Serial connection closed.")


if __name__ == "__main__":
    main()
