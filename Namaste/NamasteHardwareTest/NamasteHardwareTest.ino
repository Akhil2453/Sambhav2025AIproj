#include <Servo.h>
#include <Adafruit_NeoPixel.h>

// --------- CONFIG ---------
#define SERVO_PIN      9
#define NEOPIXEL_PIN   6
#define NUM_PIXELS     36

const unsigned long TRIGGER_DURATION = 10000UL;  // 10 seconds

// --------- GLOBALS ---------
Servo myServo;
Adafruit_NeoPixel strip(NUM_PIXELS, NEOPIXEL_PIN, NEO_GRB + NEO_KHZ800);

bool triggered = false;
unsigned long triggerStart = 0;
uint16_t rainbowOffset = 0;

// --------- HELPER FUNCTIONS ---------

void setAllRed() {
  for (uint16_t i = 0; i < NUM_PIXELS; i++) {
    strip.setPixelColor(i, strip.Color(255, 0, 0));  // RED
  }
  strip.show();
}

uint32_t wheel(byte pos) {
  // Input 0-255, returns rainbow color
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

void handleSerial() {
  if (Serial.available()) {
    String cmd = Serial.readStringUntil('\n');
    cmd.trim();
    cmd.toUpperCase();

    if (cmd == "TRIGGER") {
      // Start the 10-second effect
      triggered = true;
      triggerStart = millis();
      myServo.write(90);  // move to 90 degrees
      Serial.println("ACK:TRIGGER");
    } else if (cmd == "RESET") {
      // Force stop and go back to default
      triggered = false;
      myServo.write(0);
      setAllRed();
      Serial.println("ACK:RESET");
    }
  }
}

// --------- SETUP & LOOP ---------

void setup() {
  Serial.begin(115200);

  myServo.attach(SERVO_PIN);
  myServo.write(0);  // default position

  strip.begin();
  strip.show();  // clear
  setAllRed();  // default LED state

  Serial.println("Namaste hardware ready.");
}

void loop() {
  handleSerial();

  if (triggered) {
    // Maintain servo at 90 degrees
    myServo.write(90);

    // Run rainbow animation on NeoPixel
    rainbowStep();
    delay(30);  // small delay to make animation visible

    // Check if 10 seconds have passed
    unsigned long now = millis();
    if (now - triggerStart >= TRIGGER_DURATION) {
      triggered = false;

      // Return to default state
      myServo.write(0);
      setAllRed();
      Serial.println("INFO:Trigger period ended, back to default.");
    }
  } else {
    // Default state: servo at 0, LEDs solid red
    // (already set; nothing needed here unless you want extra behavior)
    delay(10);
  }
}
