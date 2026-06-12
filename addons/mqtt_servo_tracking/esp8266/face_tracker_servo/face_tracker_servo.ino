#define USE_US_TIMER
#include <ESP8266WiFi.h>
#include <PubSubClient.h>
#include <Servo.h>

// Wi-Fi settings
const char* WIFI_SSID = "headie-one";
const char* WIFI_PASSWORD = "defence!04";

// MQTT settings
const char* MQTT_SERVER = "157.173.101.159";
const uint16_t MQTT_PORT = 1883;
const char* MQTT_TOPIC = "arise/solo-leveling/movement";
const char* MQTT_CLIENT_ID = "arise-solo-leveling-servo";

// Servo configuration
const uint8_t SERVO_PIN = 14; // D5
const int SERVO_MIN_ANGLE = 15;
const int SERVO_MAX_ANGLE = 165;
const int SERVO_CENTER_ANGLE = 90;
const int TRACK_STEP = 2;
const int SEARCH_STEP = 4;
const int CENTER_STEP = 3;
const unsigned long TRACK_INTERVAL_MS = 35;
const unsigned long SEARCH_INTERVAL_MS = 40;
const unsigned long CENTER_INTERVAL_MS = 30;
const unsigned long ACTIVE_COMMAND_TIMEOUT_MS = 3000;
const unsigned long IDLE_COMMAND_TIMEOUT_MS = 1200;

const bool REVERSE_SERVO = true;

enum MovementCommand {
  CMD_IDLE,
  CMD_LEFT,
  CMD_RIGHT,
  CMD_CENTER,
  CMD_SEARCH
};

WiFiClient wifiClient;
PubSubClient mqttClient(wifiClient);
Servo panServo;

MovementCommand currentCommand = CMD_IDLE;
int servoAngle = SERVO_CENTER_ANGLE;
int sweepDirection = 1;
unsigned long lastMoveAt = 0;
unsigned long lastReconnectAttempt = 0;
unsigned long lastCommandAt = 0;

void setServoAngle(int angle) {
  angle = constrain(angle, SERVO_MIN_ANGLE, SERVO_MAX_ANGLE);
  if (angle == servoAngle) return;
  servoAngle = angle;
  panServo.write(servoAngle);
}

void applyTrackingStep(int logicalDirection) {
  int direction = REVERSE_SERVO ? -logicalDirection : logicalDirection;
  setServoAngle(servoAngle + (direction * TRACK_STEP));
}

MovementCommand parseCommand(String message) {
  message.trim();
  message.toUpperCase();

  if (message.startsWith("CMD_")) {
    message = message.substring(4);
  }

  if (message == "MOVED_LEFT") return CMD_LEFT;
  if (message == "MOVED_RIGHT") return CMD_RIGHT;
  if (message == "CENTERED") return CMD_CENTER;
  if (message == "OUT_OF_FRAME") return CMD_SEARCH;
  if (message == "STOPPED") return CMD_IDLE;

  if (message == "LEFT") return CMD_LEFT;
  if (message == "RIGHT") return CMD_RIGHT;
  if (message == "CENTER") return CMD_CENTER;
  if (message == "SEARCH") return CMD_SEARCH;
  if (message == "IDLE") return CMD_IDLE;
  return CMD_IDLE;
}

bool isActiveCommand(MovementCommand cmd) {
  return cmd == CMD_LEFT || cmd == CMD_RIGHT || cmd == CMD_SEARCH;
}

void mqttCallback(char* topic, byte* payload, unsigned int length) {
  String message = "";
  message.reserve(length + 1);
  for (unsigned int i = 0; i < length; i++) {
    message += (char)payload[i];
  }

  currentCommand = parseCommand(message);
  lastCommandAt = millis();

  Serial.print("[MQTT] Received: ");
  Serial.println(message);
}

void handleSerial() {
  if (Serial.available() > 0) {
    String input = Serial.readStringUntil('\n');
    MovementCommand newCmd = parseCommand(input);

    if (newCmd != CMD_IDLE || input.indexOf("IDLE") >= 0 || input.indexOf("STOPPED") >= 0) {
      currentCommand = newCmd;
      lastCommandAt = millis();
      Serial.print("[SERIAL] Executing: ");
      Serial.println(input);
    }
  }
}

void printWifiStatus(wl_status_t status) {
  Serial.print("[WiFi] Status: ");
  switch (status) {
    case WL_IDLE_STATUS: Serial.println("IDLE"); break;
    case WL_NO_SSID_AVAIL: Serial.println("NO_SSID — network name not found (check SSID / 2.4GHz)"); break;
    case WL_SCAN_COMPLETED: Serial.println("SCAN_COMPLETED"); break;
    case WL_CONNECTED: Serial.println("CONNECTED"); break;
    case WL_CONNECT_FAILED: Serial.println("CONNECT_FAILED — wrong password or router rejected"); break;
    case WL_CONNECTION_LOST: Serial.println("CONNECTION_LOST"); break;
    case WL_DISCONNECTED: Serial.println("DISCONNECTED"); break;
    default: Serial.println((int)status); break;
  }
}

void connectWiFi() {
  if (WiFi.status() == WL_CONNECTED) return;

  Serial.println();
  Serial.print("[WiFi] SSID: ");
  Serial.println(WIFI_SSID);
  Serial.println("[WiFi] ESP8266 needs 2.4 GHz Wi-Fi (not 5 GHz only).");

  WiFi.mode(WIFI_STA);
  WiFi.persistent(false);
  WiFi.disconnect(true);
  delay(100);

  // Reduce peak current during Wi-Fi join (servo draw can cause brownouts).
  panServo.detach();
  delay(50);

  Serial.print("[WiFi] Connecting");
  WiFi.begin(WIFI_SSID, WIFI_PASSWORD);

  unsigned long start = millis();
  while (WiFi.status() != WL_CONNECTED && millis() - start < 25000) {
    delay(500);
    Serial.print(".");
  }

  panServo.attach(SERVO_PIN);
  setServoAngle(servoAngle);

  if (WiFi.status() == WL_CONNECTED) {
    Serial.println();
    Serial.print("[WiFi] Connected — IP: ");
    Serial.println(WiFi.localIP());
  } else {
    Serial.println();
    Serial.println("[WiFi] Failed");
    printWifiStatus(WiFi.status());
  }
}

bool connectMqtt() {
  if (mqttClient.connected()) return true;

  if (WiFi.status() != WL_CONNECTED) {
    return false;
  }

  if (millis() - lastReconnectAttempt < 5000) return false;
  lastReconnectAttempt = millis();

  Serial.print("[MQTT] Connecting to ");
  Serial.print(MQTT_SERVER);
  Serial.print(":");
  Serial.print(MQTT_PORT);
  Serial.print(" ... ");
  if (!mqttClient.connect(MQTT_CLIENT_ID)) {
    Serial.print("Failed, rc=");
    Serial.print(mqttClient.state());
    Serial.println(" (-2 = no network path to broker; fix Wi-Fi first)");
    return false;
  }

  Serial.println(" Connected");
  mqttClient.subscribe(MQTT_TOPIC);
  return true;
}

void handleServo() {
  unsigned long now = millis();

  unsigned long timeout = isActiveCommand(currentCommand)
    ? ACTIVE_COMMAND_TIMEOUT_MS
    : IDLE_COMMAND_TIMEOUT_MS;

  if (currentCommand != CMD_IDLE && (now - lastCommandAt) > timeout) {
    currentCommand = CMD_IDLE;
  }

  if (currentCommand == CMD_CENTER) {
    if (now - lastMoveAt < CENTER_INTERVAL_MS) return;
    lastMoveAt = now;

    int delta = SERVO_CENTER_ANGLE - servoAngle;
    if (abs(delta) <= CENTER_STEP) {
      setServoAngle(SERVO_CENTER_ANGLE);
      currentCommand = CMD_IDLE;
    } else {
      setServoAngle(servoAngle + (delta > 0 ? CENTER_STEP : -CENTER_STEP));
    }
    return;
  }

  if (currentCommand == CMD_SEARCH) {
    if (now - lastMoveAt < SEARCH_INTERVAL_MS) return;
    lastMoveAt = now;

    setServoAngle(servoAngle + (sweepDirection * SEARCH_STEP));
    if (servoAngle >= SERVO_MAX_ANGLE) sweepDirection = -1;
    if (servoAngle <= SERVO_MIN_ANGLE) sweepDirection = 1;
    return;
  }

  if (now - lastMoveAt < TRACK_INTERVAL_MS) return;
  lastMoveAt = now;

  if (currentCommand == CMD_LEFT) applyTrackingStep(-1);
  else if (currentCommand == CMD_RIGHT) applyTrackingStep(1);
}

void setup() {
  Serial.begin(115200);
  delay(10);
  Serial.println("\n[SYS] ARISE Solo-Leveling Servo Ready");

  panServo.attach(SERVO_PIN);
  setServoAngle(SERVO_CENTER_ANGLE);

  mqttClient.setServer(MQTT_SERVER, MQTT_PORT);
  mqttClient.setCallback(mqttCallback);
  mqttClient.setBufferSize(512);

  connectWiFi();
  lastCommandAt = millis();
}

void loop() {
  if (WiFi.status() != WL_CONNECTED) connectWiFi();
  if (!mqttClient.connected()) connectMqtt();

  mqttClient.loop();
  handleSerial();
  handleServo();

  yield();
}
