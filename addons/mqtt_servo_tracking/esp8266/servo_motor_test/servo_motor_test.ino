/*
 * Servo motor hardware test — NO Wi-Fi, NO MQTT.
 *
 * Upload this sketch to verify wiring and servo movement before running
 * the full face_tracker_servo.ino stack.
 *
 * Arduino IDE:
 *   Board: NodeMCU 1.0 (ESP-12E Module)
 *   Port:  COM3 (or your port)
 *   Serial Monitor: 115200 baud
 *
 * On boot: auto sweep left → center → right → center.
 *
 * Serial commands (type + Enter):
 *   L or MOVED_LEFT   — step left
 *   R or MOVED_RIGHT  — step right
 *   C or CENTERED     — go to center
 *   S or OUT_OF_FRAME — sweep search pattern
 *   A                 — run auto demo again
 *   ?                 — help
 *
 * Wiring (same as main project):
 *   Servo signal → D5 (GPIO 14)
 *   Servo GND    → GND
 *   Servo VCC    → 5V (external supply recommended)
 */
#define USE_US_TIMER
#include <Servo.h>

const uint8_t SERVO_PIN = 14; // D5
const int SERVO_MIN = 15;
const int SERVO_MAX = 165;
const int SERVO_CENTER = 90;
const int STEP = 3;
const int SEARCH_STEP = 5;
const bool REVERSE_SERVO = true;

enum Mode { MODE_IDLE, MODE_LEFT, MODE_RIGHT, MODE_CENTER, MODE_SEARCH };

Servo panServo;
int angle = SERVO_CENTER;
int sweepDir = 1;
Mode mode = MODE_IDLE;
unsigned long lastMoveMs = 0;
const unsigned long MOVE_EVERY_MS = 45;
const unsigned long SEARCH_EVERY_MS = 50;

void writeAngle(int a) {
  a = constrain(a, SERVO_MIN, SERVO_MAX);
  if (a == angle) return;
  angle = a;
  panServo.write(angle);
  Serial.print("[SERVO] angle=");
  Serial.println(angle);
}

void stepLogical(int direction) {
  int d = REVERSE_SERVO ? -direction : direction;
  writeAngle(angle + d * STEP);
}

void goCenter() {
  writeAngle(SERVO_CENTER);
  mode = MODE_IDLE;
}

void printHelp() {
  Serial.println();
  Serial.println("Commands: L=left  R=right  C=center  S=search sweep  A=auto demo  ?=help");
  Serial.println();
}

void runAutoDemo() {
  Serial.println("[TEST] Auto demo starting...");
  writeAngle(SERVO_MIN);
  delay(600);
  writeAngle(SERVO_CENTER);
  delay(600);
  writeAngle(SERVO_MAX);
  delay(600);
  writeAngle(SERVO_CENTER);
  Serial.println("[TEST] Auto demo done.");
}

void handleSerial() {
  if (!Serial.available()) return;

  String cmd = Serial.readStringUntil('\n');
  cmd.trim();
  cmd.toUpperCase();

  if (cmd == "?" || cmd == "H" || cmd == "HELP") {
    printHelp();
    return;
  }
  if (cmd == "A" || cmd == "AUTO") {
    runAutoDemo();
    return;
  }
  if (cmd == "L" || cmd == "LEFT" || cmd == "MOVED_LEFT") {
    mode = MODE_LEFT;
    Serial.println("[TEST] Mode: LEFT");
    return;
  }
  if (cmd == "R" || cmd == "RIGHT" || cmd == "MOVED_RIGHT") {
    mode = MODE_RIGHT;
    Serial.println("[TEST] Mode: RIGHT");
    return;
  }
  if (cmd == "C" || cmd == "CENTER" || cmd == "CENTERED") {
    mode = MODE_CENTER;
    Serial.println("[TEST] Mode: CENTER");
    return;
  }
  if (cmd == "S" || cmd == "SEARCH" || cmd == "OUT_OF_FRAME") {
    mode = MODE_SEARCH;
    Serial.println("[TEST] Mode: SEARCH sweep");
    return;
  }
  if (cmd == "STOP" || cmd == "STOPPED" || cmd == "IDLE") {
    mode = MODE_IDLE;
    Serial.println("[TEST] Mode: STOP");
    return;
  }

  Serial.print("[TEST] Unknown command: ");
  Serial.println(cmd);
  printHelp();
}

void tickMotion() {
  unsigned long now = millis();

  switch (mode) {
    case MODE_LEFT:
      if (now - lastMoveMs >= MOVE_EVERY_MS) {
        lastMoveMs = now;
        stepLogical(-1);
      }
      break;
    case MODE_RIGHT:
      if (now - lastMoveMs >= MOVE_EVERY_MS) {
        lastMoveMs = now;
        stepLogical(1);
      }
      break;
    case MODE_CENTER:
      if (angle == SERVO_CENTER) {
        mode = MODE_IDLE;
      } else if (now - lastMoveMs >= MOVE_EVERY_MS) {
        lastMoveMs = now;
        int delta = SERVO_CENTER - angle;
        writeAngle(angle + (delta > 0 ? STEP : -STEP));
      }
      break;
    case MODE_SEARCH:
      if (now - lastMoveMs >= SEARCH_EVERY_MS) {
        lastMoveMs = now;
        writeAngle(angle + sweepDir * SEARCH_STEP);
        if (angle >= SERVO_MAX) sweepDir = -1;
        if (angle <= SERVO_MIN) sweepDir = 1;
      }
      break;
    default:
      break;
  }
}

void setup() {
  Serial.begin(115200);
  delay(200);
  Serial.println();
  Serial.println("========================================");
  Serial.println("  ARISE Servo Motor Test (no Wi-Fi)");
  Serial.println("  Pin D5 / GPIO 14");
  Serial.println("========================================");

  panServo.attach(SERVO_PIN);
  writeAngle(SERVO_CENTER);
  delay(500);
  runAutoDemo();
  printHelp();
}

void loop() {
  handleSerial();
  tickMotion();
  yield();
}
