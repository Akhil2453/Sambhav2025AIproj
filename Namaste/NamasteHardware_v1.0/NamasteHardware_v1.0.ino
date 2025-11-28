#include <Servo.h>
#include <Adafruit_NeoPixel.h>

// --------- CONFIG ---------
#define SERVO_PIN      9
#define NEOPIXEL_PIN   6
#define NUM_PIXELS     35

// --------- GLOBALS ---------
Servo myServo;
Adafruit_NeoPixel strip(NUM_PIXELS, NEOPIXEL_PIN, NEO_GRB + NEO_KHZ800);

bool rainbowActive = false;
uint16_t rainbowOffset = 0;


// --------- HELPERS ---------

void setAllRed() {
  for (uint16_t i = 0; i < NUM_PIXELS; i++) {
    strip.setPixelColor(i, strip.Color(255, 0, 0));  // RED
  }
  strip.show();
}

void clearStrip() {
  for (uint16_t i = 0; i < NUM_PIXELS; i++) {
    strip.setPixelColor(i, 0);
  }
  strip.show();
}

uint32_t wheel(byte pos) {
  // 0-255 -> rainbow
  if (pos < 85) {
    return strip.Color(pos * 3, 255 - pos * 3, 0);
  } else if (pos < 170) {
    pos -= 85;
    return strip.Color(255 - pos * 3, 0, pos * 3);
  } else {
    pos -= 170;
    return strip.Color(0, pos * 3, 255 - pos * 3);
  }
}

void rainbowStep() {
  for (uint16_t i = 0; i < NUM_PIXELS; i++) {
    uint8_t colorIndex = (i * 256 / NUM_PIXELS + rainbowOffset) & 0xFF;
    strip.setPixelColor(i, wheel(colorIndex));
  }
  strip.show();
  rainbowOffset++;
}

void processCommand(const String &cmd) {
  // Example commands:
  //   SERVO:0
  //   SERVO:90
  //   LED:RED
  //   LED:OFF
  //   LED:RAINBOW_ON
  //   LED:RAINBOW_OFF

  if (cmd.startsWith("SERVO:")) {
    String angleStr = cmd.substring(6);
    int angle = angleStr.toInt();
    if (angle < 0) angle = 0;
    if (angle > 180) angle = 180;
    myServo.write(angle);
    Serial.print("ACK:SERVO:");
    Serial.println(angle);
  }
  else if (cmd == "LED:RED") {
    rainbowActive = false;
    setAllRed();
    Serial.println("ACK:LED:RED");
  }
  else if (cmd == "LED:OFF") {
    rainbowActive = false;
    clearStrip();
    Serial.println("ACK:LED:OFF");
  }
  else if (cmd == "LED:RAINBOW_ON") {
    rainbowActive = true;
    Serial.println("ACK:LED:RAINBOW_ON");
  }
  else if (cmd == "LED:RAINBOW_OFF") {
    rainbowActive = false;
    setAllRed();
    Serial.println("ACK:LED:RAINBOW_OFF");
  }
}


// --------- SETUP & LOOP ---------

void setup() {
  Serial.begin(115200);

  myServo.attach(SERVO_PIN);
  myServo.write(0);  // default

  strip.begin();
  strip.show();
  setAllRed();  // default state

  Serial.println("Namaste Python Driver ready.");
}

void loop() {
  // 1) Handle serial commands
  if (Serial.available()) {
    String line = Serial.readStringUntil('\n');
    line.trim();
    line.toUpperCase();
    if (line.length() > 0) {
      processCommand(line);
    }
  }

  // 2) Handle LED animation if active
  if (rainbowActive) {
    rainbowStep();
    delay(25);
  } else {
    delay(5);
  }
}
