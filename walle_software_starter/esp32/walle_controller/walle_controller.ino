/*
  WALL-E ESP32 Controller Firmware — Physical Sensor Integration & Command Server.

  COMMUNICATION PROTOCOL SPECIFICATION:
  FastAPI / esp32_comm.py and ESP32 exchange newline-delimited JSON messages over Serial (115200 baud).

  Command Format (Host -> ESP32):
    {"cmd": "STOP"|"FORWARD"|"REVERSE"|"LEFT"|"RIGHT"|"SET_SPEED", "speed": 0-255, "seq": int, "ts": float}

  Response Format (ESP32 -> Host):
    {"status": "ok"|"error", "cmd": "<command>", "speed": <speed>, "seq": <seq>, "state": "RUNNING"|"STOPPED"}

  Telemetry Format (ESP32 -> Host, periodic at 10 Hz):
    {"type":"telemetry","distance_cm":45.2,"obstacle":false,"imu":{"ax":0.02,"ay":-0.01,"az":0.98,"gx":0.1,"gy":-0.2,"gz":0.0},"timestamp_ms":12345}

  Safety Guarantees:
  - STOP command immediately forces speed = 0 and halts motors.
  - STOP has absolute priority over every movement command.
  - Watchdog: If no command is received within 1.0 second during motion, controller halts (STOP).
  - Physical motor outputs are protected by HARDWARE_MOTORS_ENABLED safety gate (default false).
  - Sensor echo timeout is bounded (25ms) so sensor absence/failure cannot block motor loop.
  - Ultrasonic reading is cached once per telemetry tick rather than duplicated.
  - I2C bus communications have timeout protection (25ms).
*/

#include <Wire.h>

// ============================================================================
// SAFETY CONFIGURATION & BUILD SWITCHES
// ============================================================================
// Hardware motor safety latch: set to true ONLY when physical L298N connections
// and bench tests have been completed.
#define HARDWARE_MOTORS_ENABLED false

// Bench-test override for ultrasonic fail-safe:
// When false (default), forward motion is strictly blocked if the ultrasonic sensor
// is disconnected or returns an invalid reading (-1.0 / timeout).
// When true, allows bench-testing forward drive without an ultrasonic sensor connected.
#define BENCH_TEST_ALLOW_BLIND_FORWARD false

// Wi-Fi is disabled by default for USB-serial development to guarantee immediate,
// non-blocking boot and prevent hardcoded credentials. Set ENABLE_WIFI to true if needed.
#define ENABLE_WIFI false

#if ENABLE_WIFI
#include <WiFi.h>
#include <WebServer.h>
// Optional: replace or override with credentials from secrets.h if available
#if __has_include("secrets.h")
  #include "secrets.h"
#else
  const char* WIFI_SSID = "YOUR_WIFI_SSID";
  const char* WIFI_PASSWORD = "YOUR_WIFI_PASSWORD";
#endif
WebServer server(80);
bool wifiConnected = false;
#endif

// ============================================================================
// PIN CONFIGURATION (Confirmed L298N & Sensor Pinouts)
// ============================================================================
// L298N Dual Motor Driver Pins
const int PIN_ENA = 4;   // PWM Left Motor enable
const int PIN_IN1 = 5;   // Left Motor Direction 1
const int PIN_IN2 = 6;   // Left Motor Direction 2
const int PIN_IN3 = 7;   // Right Motor Direction 1
const int PIN_IN4 = 15;  // Right Motor Direction 2
const int PIN_ENB = 16;  // PWM Right Motor enable

// HC-SR04 Ultrasonic Sensor Pins
const int PIN_TRIG = 17;
const int PIN_ECHO = 18;

// MPU6050 6-DoF IMU I2C Pins
const int PIN_SDA = 21;
const int PIN_SCL = 22;
const uint8_t MPU6050_ADDR = 0x68;
const uint8_t MPU6050_PWR_MGMT_1 = 0x6B;
const uint8_t MPU6050_ACCEL_XOUT_H = 0x3B;

// ============================================================================
// PWM CONFIGURATION (Dual Core 2.x and Core 3.x Compatibility)
// ============================================================================
const int PWM_FREQ = 1000;         // 1 kHz PWM frequency for L298N
const int PWM_RESOLUTION = 8;      // 8-bit resolution (0-255)
const int PWM_CHANNEL_LEFT = 0;    // Channel 0 for Left Motor (Core 2.x)
const int PWM_CHANNEL_RIGHT = 1;   // Channel 1 for Right Motor (Core 2.x)

// ============================================================================
// STATE VARIABLES & WATCHDOG
// ============================================================================
unsigned long lastCommandTime = 0;
const unsigned long WATCHDOG_TIMEOUT_MS = 1000;
String currentCommand = "STOP";
int currentSpeed = 0;

// Differential motor targets: range -255 to 255 (sign = direction)
int targetLeftPwm = 0;
int targetRightPwm = 0;

// Cached sensor states
bool imuAvailable = false;
float cachedDistanceCm = -1.0;
bool cachedObstacle = false;
unsigned long lastTelemetryTime = 0;
const unsigned long TELEMETRY_INTERVAL_MS = 100; // 10 Hz
const float OBSTACLE_THRESHOLD_CM = 30.0;

// IMU Telemetry Data
struct IMUData {
  float ax, ay, az;
  float gx, gy, gz;
};
IMUData lastImuData = {0, 0, 0, 0, 0, 0};

// Forward function declarations
void applyMotorOutputs(int leftPwm, int rightPwm);
void computeDifferentialDrive(const String& cmd, int speed);
void executeMotorCommand(const String& cmd, int speed, int seq = -1);
float readUltrasonic();
bool initMPU6050();
bool readMPU6050(IMUData &data);
void broadcastTelemetry();
void handleSerialCommands();
#if ENABLE_WIFI
void setupWiFi();
void setupHttpRoutes();
#endif

// ============================================================================
// SETUP
// ============================================================================
void setup() {
  // 1. Initialize Serial communication immediately for USB interface
  Serial.begin(115200);
  delay(50);
  Serial.println();
  Serial.println(F("{\"status\":\"info\",\"msg\":\"WALL-E ESP32 Firmware Booting\"}"));

  // 2. Configure L298N Motor Pins
  pinMode(PIN_IN1, OUTPUT);
  pinMode(PIN_IN2, OUTPUT);
  pinMode(PIN_IN3, OUTPUT);
  pinMode(PIN_IN4, OUTPUT);
  digitalWrite(PIN_IN1, LOW);
  digitalWrite(PIN_IN2, LOW);
  digitalWrite(PIN_IN3, LOW);
  digitalWrite(PIN_IN4, LOW);

  // Configure PWM for ENA and ENB (Core 2.x vs Core 3.x compatibility)
#if defined(ESP_ARDUINO_VERSION_MAJOR) && (ESP_ARDUINO_VERSION_MAJOR >= 3)
  ledcAttach(PIN_ENA, PWM_FREQ, PWM_RESOLUTION);
  ledcAttach(PIN_ENB, PWM_FREQ, PWM_RESOLUTION);
  ledcWrite(PIN_ENA, 0);
  ledcWrite(PIN_ENB, 0);
#else
  ledcSetup(PWM_CHANNEL_LEFT, PWM_FREQ, PWM_RESOLUTION);
  ledcAttachPin(PIN_ENA, PWM_CHANNEL_LEFT);
  ledcSetup(PWM_CHANNEL_RIGHT, PWM_FREQ, PWM_RESOLUTION);
  ledcAttachPin(PIN_ENB, PWM_CHANNEL_RIGHT);
  ledcWrite(PWM_CHANNEL_LEFT, 0);
  ledcWrite(PWM_CHANNEL_RIGHT, 0);
#endif

  // Initial safe halt
  applyMotorOutputs(0, 0);

  // 3. Configure HC-SR04 Pins
  pinMode(PIN_TRIG, OUTPUT);
  pinMode(PIN_ECHO, INPUT);
  digitalWrite(PIN_TRIG, LOW);

  // 4. Configure I2C for MPU6050 with timeout protection
  Wire.begin(PIN_SDA, PIN_SCL);
  Wire.setTimeOut(25); // Prevent bus lockup if MPU6050 is disconnected or noisy
  imuAvailable = initMPU6050();
  if (imuAvailable) {
    Serial.println(F("{\"status\":\"info\",\"msg\":\"MPU6050 initialized successfully\"}"));
  } else {
    Serial.println(F("{\"status\":\"warning\",\"msg\":\"MPU6050 not detected - IMU telemetry disabled\"}"));
  }

  // 5. Setup optional Wi-Fi & WebServer
#if ENABLE_WIFI
  setupWiFi();
  setupHttpRoutes();
#endif

  lastCommandTime = millis();
  lastTelemetryTime = millis();
  Serial.println(F("{\"status\":\"ready\",\"model\":\"WALL-E\",\"baud\":115200}"));
}

// ============================================================================
// MAIN LOOP
// ============================================================================
void loop() {
  unsigned long now = millis();

  // 1. Process host commands over Serial
  handleSerialCommands();

#if ENABLE_WIFI
  if (wifiConnected) {
    server.handleClient();
  }
#endif

  // 2. Safety Watchdog: If no command received for >1.0s while running, halt immediately
  if (currentCommand != "STOP" && (now - lastCommandTime > WATCHDOG_TIMEOUT_MS)) {
    Serial.println(F("{\"status\":\"warning\",\"msg\":\"Watchdog timeout - forcing STOP\"}"));
    executeMotorCommand("STOP", 0);
  }

  // 3. Sensor Sampling & Telemetry Broadcast (10 Hz periodic)
  if (now - lastTelemetryTime >= TELEMETRY_INTERVAL_MS) {
    lastTelemetryTime = now;

    // Single ultrasonic sample per cycle
    cachedDistanceCm = readUltrasonic();
    cachedObstacle = (cachedDistanceCm > 0.0 && cachedDistanceCm <= OBSTACLE_THRESHOLD_CM);

    // Read IMU if available
    if (imuAvailable) {
      if (!readMPU6050(lastImuData)) {
        // Soft error reading IMU
      }
    }

    // Safety: If moving forward, enforce ultrasonic clearance:
    // 1. Halt if an obstacle is within threshold (cachedObstacle == true).
    // 2. Halt if ultrasonic reading is invalid/unavailable (cachedDistanceCm <= 0.0)
    //    unless explicitly bypassed via BENCH_TEST_ALLOW_BLIND_FORWARD.
    if (currentCommand == "FORWARD") {
      if (cachedObstacle) {
        Serial.println(F("{\"status\":\"warning\",\"msg\":\"Ultrasonic obstacle detected - emergency STOP\"}"));
        executeMotorCommand("STOP", 0);
      } else if (cachedDistanceCm <= 0.0) {
#if !BENCH_TEST_ALLOW_BLIND_FORWARD
        Serial.println(F("{\"status\":\"warning\",\"msg\":\"Ultrasonic unavailable - fail-safe forward STOP\"}"));
        executeMotorCommand("STOP", 0);
#endif
      }
    }

    // Send JSON telemetry packet
    broadcastTelemetry();
  }
}

// ============================================================================
// MOTOR CONTROL & DIFFERENTIAL DRIVE
// ============================================================================

/**
 * Maps differential motor targets to physical L298N H-Bridge logic and PWM.
 * If HARDWARE_MOTORS_ENABLED is false, outputs remain strictly 0 for safety.
 */
void applyMotorOutputs(int leftPwm, int rightPwm) {
#if !HARDWARE_MOTORS_ENABLED
  // Guarded mode: All physical pins remain LOW and PWM at 0
  digitalWrite(PIN_IN1, LOW);
  digitalWrite(PIN_IN2, LOW);
  digitalWrite(PIN_IN3, LOW);
  digitalWrite(PIN_IN4, LOW);
#if defined(ESP_ARDUINO_VERSION_MAJOR) && (ESP_ARDUINO_VERSION_MAJOR >= 3)
  ledcWrite(PIN_ENA, 0);
  ledcWrite(PIN_ENB, 0);
#else
  ledcWrite(PWM_CHANNEL_LEFT, 0);
  ledcWrite(PWM_CHANNEL_RIGHT, 0);
#endif
  return;
#else
  // --- Left Motor Direction & PWM ---
  int dutyLeft = constrain(abs(leftPwm), 0, 255);
  if (leftPwm > 0) {
    digitalWrite(PIN_IN1, HIGH);
    digitalWrite(PIN_IN2, LOW);
  } else if (leftPwm < 0) {
    digitalWrite(PIN_IN1, LOW);
    digitalWrite(PIN_IN2, HIGH);
  } else {
    digitalWrite(PIN_IN1, LOW);
    digitalWrite(PIN_IN2, LOW);
    dutyLeft = 0;
  }

  // --- Right Motor Direction & PWM ---
  int dutyRight = constrain(abs(rightPwm), 0, 255);
  if (rightPwm > 0) {
    digitalWrite(PIN_IN3, HIGH);
    digitalWrite(PIN_IN4, LOW);
  } else if (rightPwm < 0) {
    digitalWrite(PIN_IN3, LOW);
    digitalWrite(PIN_IN4, HIGH);
  } else {
    digitalWrite(PIN_IN3, LOW);
    digitalWrite(PIN_IN4, LOW);
    dutyRight = 0;
  }

  // --- Write PWM Duties ---
#if defined(ESP_ARDUINO_VERSION_MAJOR) && (ESP_ARDUINO_VERSION_MAJOR >= 3)
  ledcWrite(PIN_ENA, dutyLeft);
  ledcWrite(PIN_ENB, dutyRight);
#else
  ledcWrite(PWM_CHANNEL_LEFT, dutyLeft);
  ledcWrite(PWM_CHANNEL_RIGHT, dutyRight);
#endif

#endif
}

/**
 * Computes signed differential PWM values based on active command and speed.
 */
void computeDifferentialDrive(const String& cmd, int speed) {
  speed = constrain(speed, 0, 255);

  if (cmd == "FORWARD") {
    targetLeftPwm = speed;
    targetRightPwm = speed;
  } else if (cmd == "REVERSE") {
    targetLeftPwm = -speed;
    targetRightPwm = -speed;
  } else if (cmd == "LEFT") {
    // Skid-steer rotate left: left reverse, right forward
    targetLeftPwm = -speed;
    targetRightPwm = speed;
  } else if (cmd == "RIGHT") {
    // Skid-steer rotate right: left forward, right reverse
    targetLeftPwm = speed;
    targetRightPwm = -speed;
  } else {
    // STOP or unknown
    targetLeftPwm = 0;
    targetRightPwm = 0;
  }

  applyMotorOutputs(targetLeftPwm, targetRightPwm);
}

/**
 * Core command executor for motor commands.
 * Handles STOP priority, SET_SPEED without halting active direction, and state reporting.
 */
void executeMotorCommand(const String& cmd, int speed, int seq) {
  lastCommandTime = millis();

  if (cmd == "STOP") {
    currentCommand = "STOP";
    currentSpeed = 0;
    targetLeftPwm = 0;
    targetRightPwm = 0;
    applyMotorOutputs(0, 0);
  } else if (cmd == "SET_SPEED") {
    // Correct SET_SPEED semantics:
    // 1. If currently STOPPED, keep the robot STOPPED and speed at zero.
    // 2. If speed is set to zero while moving, transition to STOP.
    // 3. Otherwise update active movement speed without changing direction.
    if (currentCommand == "STOP") {
      currentSpeed = 0;
      targetLeftPwm = 0;
      targetRightPwm = 0;
      applyMotorOutputs(0, 0);
    } else {
      int newSpeed = constrain(speed, 0, 255);
      if (newSpeed == 0) {
        currentCommand = "STOP";
        currentSpeed = 0;
        targetLeftPwm = 0;
        targetRightPwm = 0;
        applyMotorOutputs(0, 0);
      } else {
        currentSpeed = newSpeed;
        computeDifferentialDrive(currentCommand, currentSpeed);
      }
    }
  } else if (cmd == "FORWARD" || cmd == "REVERSE" || cmd == "LEFT" || cmd == "RIGHT") {
    // If attempting FORWARD without valid ultrasonic clearance, enforce fail-safe
    if (cmd == "FORWARD" && (cachedObstacle || cachedDistanceCm <= 0.0)) {
#if !BENCH_TEST_ALLOW_BLIND_FORWARD
      Serial.println(F("{\"status\":\"warning\",\"msg\":\"FORWARD rejected: ultrasonic path not clear or sensor unavailable\"}"));
      executeMotorCommand("STOP", 0, seq);
      return;
#endif
    }
    currentCommand = cmd;
    currentSpeed = constrain(speed, 0, 255);
    computeDifferentialDrive(currentCommand, currentSpeed);
  } else {
    // Unknown command
    Serial.print(F("{\"status\":\"error\",\"msg\":\"Unknown command\",\"cmd\":\""));
    Serial.print(cmd);
    Serial.println(F("\"}"));
    return;
  }

  // Send acknowledgement packet matching esp32_comm.py expectation:
  // {"status": "ok", "cmd": "<command>", "speed": <speed>, "seq": <seq>, "state": "RUNNING"|"STOPPED"}
  String state = (currentCommand == "STOP") ? "STOPPED" : "RUNNING";
  Serial.print(F("{\"status\":\"ok\",\"cmd\":\""));
  Serial.print(cmd);
  Serial.print(F("\",\"speed\":"));
  Serial.print(currentSpeed);
  if (seq >= 0) {
    Serial.print(F(",\"seq\":"));
    Serial.print(seq);
  }
  Serial.print(F(",\"state\":\""));
  Serial.print(state);
  Serial.println(F("\"}"));
}

// ============================================================================
// SENSOR INTEGRATION: HC-SR04 & MPU6050
// ============================================================================

/**
 * Reads distance from HC-SR04 in centimeters.
 * Bounded with 25ms timeout (~4.3m max range) to avoid blocking main loop.
 */
float readUltrasonic() {
  digitalWrite(PIN_TRIG, LOW);
  delayMicroseconds(2);
  digitalWrite(PIN_TRIG, HIGH);
  delayMicroseconds(10);
  digitalWrite(PIN_TRIG, LOW);

  // 25000 us timeout corresponds to ~430 cm maximum distance
  unsigned long duration = pulseIn(PIN_ECHO, HIGH, 25000);

  if (duration == 0) {
    return -1.0; // Out of range or sensor disconnected
  }

  // Speed of sound: 343 m/s = 0.0343 cm/us -> distance = (duration * 0.0343) / 2
  float distanceCm = (float)duration * 0.0343f / 2.0f;
  return distanceCm;
}

/**
 * Initializes MPU6050 over I2C. Returns true if sensor is present and woke up.
 */
bool initMPU6050() {
  Wire.beginTransmission(MPU6050_ADDR);
  byte error = Wire.endTransmission();
  if (error != 0) {
    return false; // Device not acknowledged at 0x68
  }

  // Wake up MPU6050 by writing 0 to power management register 1
  Wire.beginTransmission(MPU6050_ADDR);
  Wire.write(MPU6050_PWR_MGMT_1);
  Wire.write(0);
  if (Wire.endTransmission() != 0) {
    return false;
  }

  return true;
}

/**
 * Reads 14 bytes of accelerometer, temperature, and gyro data from MPU6050.
 */
bool readMPU6050(IMUData &data) {
  Wire.beginTransmission(MPU6050_ADDR);
  Wire.write(MPU6050_ACCEL_XOUT_H);
  if (Wire.endTransmission(false) != 0) {
    return false;
  }

  uint8_t bytesRead = Wire.requestFrom(MPU6050_ADDR, (uint8_t)14, (uint8_t)true);
  if (bytesRead < 14) {
    return false;
  }

  int16_t rawAx = (Wire.read() << 8) | Wire.read();
  int16_t rawAy = (Wire.read() << 8) | Wire.read();
  int16_t rawAz = (Wire.read() << 8) | Wire.read();
  int16_t rawTemp = (Wire.read() << 8) | Wire.read(); (void)rawTemp;
  int16_t rawGx = (Wire.read() << 8) | Wire.read();
  int16_t rawGy = (Wire.read() << 8) | Wire.read();
  int16_t rawGz = (Wire.read() << 8) | Wire.read();

  // Convert raw values:
  // Default accel sensitivity (+/- 2g): 16384 LSB/g
  // Default gyro sensitivity (+/- 250 deg/s): 131 LSB/(deg/s)
  data.ax = (float)rawAx / 16384.0f;
  data.ay = (float)rawAy / 16384.0f;
  data.az = (float)rawAz / 16384.0f;
  data.gx = (float)rawGx / 131.0f;
  data.gy = (float)rawGy / 131.0f;
  data.gz = (float)rawGz / 131.0f;

  return true;
}

/**
 * Periodically broadcasts 10 Hz JSON telemetry packet over Serial.
 * Format when sensors active:
 * {"type":"telemetry","distance_cm":45.2,"obstacle":false,"imu":{"ax":0.02,"ay":-0.01,"az":0.98,"gx":0.1,"gy":-0.2,"gz":0.0},"timestamp_ms":12345}
 * Format when sensors unavailable (null reporting):
 * {"type":"telemetry","distance_cm":null,"obstacle":false,"imu":null,"timestamp_ms":12345}
 */
void broadcastTelemetry() {
  Serial.print(F("{\"type\":\"telemetry\",\"distance_cm\":"));
  if (cachedDistanceCm > 0.0) {
    Serial.print(cachedDistanceCm, 1);
  } else {
    Serial.print(F("null"));
  }
  Serial.print(F(",\"obstacle\":"));
  Serial.print(cachedObstacle ? F("true") : F("false"));
  Serial.print(F(",\"imu\":"));
  if (imuAvailable) {
    Serial.print(F("{\"ax\":")); Serial.print(lastImuData.ax, 2); Serial.print(F(","));
    Serial.print(F("\"ay\":")); Serial.print(lastImuData.ay, 2); Serial.print(F(","));
    Serial.print(F("\"az\":")); Serial.print(lastImuData.az, 2); Serial.print(F(","));
    Serial.print(F("\"gx\":")); Serial.print(lastImuData.gx, 1); Serial.print(F(","));
    Serial.print(F("\"gy\":")); Serial.print(lastImuData.gy, 1); Serial.print(F(","));
    Serial.print(F("\"gz\":")); Serial.print(lastImuData.gz, 1);
    Serial.print(F("}"));
  } else {
    Serial.print(F("null"));
  }
  Serial.print(F(",\"timestamp_ms\":"));
  Serial.print(millis());
  Serial.println(F("}"));
}

// ============================================================================
// SERIAL PROTOCOL PARSING
// ============================================================================

/**
 * Reads newline-delimited JSON commands from host over USB Serial.
 * Minimal string parser avoids heavy dynamic allocation failures on microcontrollers.
 */
void handleSerialCommands() {
  while (Serial.available() > 0) {
    String line = Serial.readStringUntil('\n');
    line.trim();
    if (line.length() == 0) continue;

    // Parse command field
    String cmd = "";
    int cmdIdx = line.indexOf("\"cmd\"");
    if (cmdIdx != -1) {
      int colonIdx = line.indexOf(':', cmdIdx);
      int startQuote = line.indexOf('\"', colonIdx);
      int endQuote = line.indexOf('\"', startQuote + 1);
      if (startQuote != -1 && endQuote != -1) {
        cmd = line.substring(startQuote + 1, endQuote);
      }
    }

    // Parse speed field
    int speed = currentSpeed;
    int speedIdx = line.indexOf("\"speed\"");
    if (speedIdx != -1) {
      int colonIdx = line.indexOf(':', speedIdx);
      int commaIdx = line.indexOf(',', colonIdx);
      int braceIdx = line.indexOf('}', colonIdx);
      int endIdx = (commaIdx != -1 && commaIdx < braceIdx) ? commaIdx : braceIdx;
      if (colonIdx != -1 && endIdx != -1) {
        String valStr = line.substring(colonIdx + 1, endIdx);
        valStr.trim();
        speed = valStr.toInt();
      }
    }

    // Parse optional seq field
    int seq = -1;
    int seqIdx = line.indexOf("\"seq\"");
    if (seqIdx != -1) {
      int colonIdx = line.indexOf(':', seqIdx);
      int commaIdx = line.indexOf(',', colonIdx);
      int braceIdx = line.indexOf('}', colonIdx);
      int endIdx = (commaIdx != -1 && commaIdx < braceIdx) ? commaIdx : braceIdx;
      if (colonIdx != -1 && endIdx != -1) {
        String seqStr = line.substring(colonIdx + 1, endIdx);
        seqStr.trim();
        seq = seqStr.toInt();
      }
    }

    if (cmd.length() > 0) {
      executeMotorCommand(cmd, speed, seq);
    } else {
      Serial.println(F("{\"status\":\"error\",\"msg\":\"Malformed JSON command - missing 'cmd'\"}"));
    }
  }
}

// ============================================================================
// OPTIONAL WI-FI & WEB SERVER
// ============================================================================
#if ENABLE_WIFI
void setupWiFi() {
  Serial.print(F("Connecting to Wi-Fi SSID: "));
  Serial.println(WIFI_SSID);
  WiFi.mode(WIFI_STA);
  WiFi.begin(WIFI_SSID, WIFI_PASSWORD);

  // Non-blocking quick attempt (max 2 seconds) so boot is not halted
  unsigned long startAttempt = millis();
  while (WiFi.status() != WL_CONNECTED && millis() - startAttempt < 2000) {
    delay(100);
    Serial.print(F("."));
  }
  Serial.println();

  if (WiFi.status() == WL_CONNECTED) {
    wifiConnected = true;
    Serial.print(F("{\"status\":\"info\",\"msg\":\"WiFi Connected\",\"ip\":\""));
    Serial.print(WiFi.localIP());
    Serial.println(F("\"}"));
  } else {
    wifiConnected = false;
    Serial.println(F("{\"status\":\"warning\",\"msg\":\"WiFi connection timed out - running in USB-only mode\"}"));
  }
}

void setupHttpRoutes() {
  server.on("/cmd", HTTP_POST, []() {
    if (server.hasArg("plain")) {
      String body = server.arg("plain");
      // Forward HTTP body to Serial handler logic
      int cmdIdx = body.indexOf("\"cmd\"");
      String cmd = "STOP";
      int speed = 0;
      if (cmdIdx != -1) {
        int colonIdx = body.indexOf(':', cmdIdx);
        int startQuote = body.indexOf('\"', colonIdx);
        int endQuote = body.indexOf('\"', startQuote + 1);
        if (startQuote != -1 && endQuote != -1) {
          cmd = body.substring(startQuote + 1, endQuote);
        }
      }
      int speedIdx = body.indexOf("\"speed\"");
      if (speedIdx != -1) {
        int colonIdx = body.indexOf(':', speedIdx);
        int endIdx = body.indexOf(',', colonIdx);
        if (endIdx == -1) endIdx = body.indexOf('}', colonIdx);
        if (colonIdx != -1 && endIdx != -1) {
          speed = body.substring(colonIdx + 1, endIdx).toInt();
        }
      }
      executeMotorCommand(cmd, speed);
      server.send(200, "application/json", "{\"status\":\"ok\"}");
    } else {
      server.send(400, "application/json", "{\"error\":\"Missing body\"}");
    }
  });

  server.on("/status", HTTP_GET, []() {
    String json = "{\"distance_cm\":" + String(cachedDistanceCm, 1) +
                  ",\"obstacle\":" + (cachedObstacle ? "true" : "false") +
                  ",\"speed\":" + String(currentSpeed) +
                  ",\"state\":\"" + ((currentCommand == "STOP") ? "STOPPED" : "RUNNING") + "\"}";
    server.send(200, "application/json", json);
  });

  server.begin();
}
#endif
