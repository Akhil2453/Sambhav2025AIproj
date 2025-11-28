#include <Servo.h>

const int ledPin = 13;

Servo gate;

void setup() {
  pinMode(ledPin, OUTPUT);
  gate.attach(9);
  gate.write(0);
  Serial.begin(9600);
}

void loop() {
  if (Serial.available() > 0) {
    char command = Serial.read();
    
    if (command == '1') {
      digitalWrite(ledPin, HIGH);
      gate.write(90);
    } 
    else if (command == '0') {
      digitalWrite(ledPin, LOW);
      gate.write(0);
    }
  }
}
