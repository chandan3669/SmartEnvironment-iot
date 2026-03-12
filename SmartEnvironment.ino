// =============================================================================
// esp32_sensor_inference.ino
// Combines real sensor readings (DHT11, MQ-2, Flame, IR) with XGBoost
// classification (sensor_model.h) to detect NORMAL / FIRE / GAS_LEAK / INTRUSION
//
// Folder layout:
//   esp32_sensor_inference/
//     esp32_sensor_inference.ino   ← this file
//     sensor_model.h               ← generated XGBoost model
//
// Libraries required:
//   - DHT sensor library (Adafruit)
//   - Adafruit Unified Sensor
//
// Alert outputs:
//   NORMAL    → Green LED steady on, buzzer silent
//   FIRE      → Red LED rapid blink + buzzer rapid beep (100ms × 5)
//   GAS_LEAK  → Yellow LED slow blink + buzzer slow beep (500ms × 3)
//   INTRUSION → Yellow + Red blink together + buzzer 2 short beeps
// =============================================================================

#include <Arduino.h>
#include <DHT.h>
#include "sensor_model.h"

// ─── Pin Definitions ──────────────────────────────────────────────────────────
#define DHT_PIN       4
#define DHT_TYPE      DHT11

#define MQ2_PIN       34    // MQ-2 analog out (ADC1, 12-bit)
#define MQ2_DO_PIN    25    // MQ-2 digital out (LOW = gas detected)
#define FLAME_PIN     35    // Flame sensor analog out
#define FLAME_DO_PIN  26    // Flame sensor digital out (LOW = flame)
#define IR_PIN        27    // IR sensor digital out (LOW = object)

// ─── Alert Output Pins ────────────────────────────────────────────────────────
#define LED_GREEN     16    // Green  LED — NORMAL
#define LED_YELLOW    17    // Yellow LED — GAS_LEAK / INTRUSION
#define LED_RED       18    // Red    LED — FIRE / INTRUSION
#define BUZZER_PIN    19    // Active buzzer (HIGH = on)

// ─── Other Normalization Ranges ───────────────────────────────────────────────
#define TEMP_MIN      0.0f
#define TEMP_MAX      100.0f
#define HUMIDITY_MIN  0.0f
#define HUMIDITY_MAX  100.0f
#define FLAME_MAX     4095.0f   // 12-bit ADC; flame sensor is inverted (4095 = no light)

// ─── MQ-2 Calibration ─────────────────────────────────────────────────────────
// RS = sensor resistance computed from ADC voltage + load resistor
// R0 = RS measured in clean air at startup (auto-calibrated)
// Sensitivity curves from MQ-2 datasheet (log-log linear):
//   ppm = 10 ^ ((log10(RS/R0) - intercept) / slope)
//
// Typical RS/R0 in clean air = 9.8 (datasheet Fig.3)
#define MQ2_RL_KOHM       10.0f   // load resistor on your module in kΩ
#define MQ2_CLEAN_RS_R0   9.8f   // expected RS/R0 ratio in clean air
#define VCC               3.3f   // supply / ADC reference voltage

// ppm ceilings — values above these clamp to 1.0
// Sized to match the UCI IoT dataset's realistic sensor range
#define CO_PPM_MAX        500.0f
#define LPG_PPM_MAX       2000.0f
#define SMOKE_PPM_MAX     1000.0f

// Startup calibration — average this many ADC samples (1 per second)
#define CALIB_SAMPLES     30
#define CALIB_INTERVAL_MS 1000

// Computed R0 stored here after calibration; safe default until then
float mq2_R0 = 10.0f;

// ─── Rolling Window ───────────────────────────────────────────────────────────
#define WINDOW_SIZE   5         // must match training window

// ─── Timing ───────────────────────────────────────────────────────────────────
#define SAMPLE_INTERVAL_MS  2000UL

// ─── Feature indices (must match training) ────────────────────────────────────
// [0]co [1]humidity [2]light [3]lpg [4]motion [5]smoke [6]temp
// [7]co_change [8]smoke_change [9]temp_change [10]lpg_change
// [11]co_mean [12]smoke_mean [13]temp_mean [14]lpg_mean
// [15]co_std  [16]smoke_std  [17]temp_std  [18]lpg_std
#define N_FEATURES 19

// ─── Objects ──────────────────────────────────────────────────────────────────
DHT dht(DHT_PIN, DHT_TYPE);
Eloquent::ML::Port::XGBClassifier classifier;

// ─── Rolling Buffers ──────────────────────────────────────────────────────────
float co_buf[WINDOW_SIZE]    = {0};
float smoke_buf[WINDOW_SIZE] = {0};
float temp_buf[WINDOW_SIZE]  = {0};
float lpg_buf[WINDOW_SIZE]   = {0};
int   buf_index = 0;
bool  buf_full  = false;

// Previous normalised values for change computation
float prev_co    = 0.0f;
float prev_smoke = 0.0f;
float prev_temp  = 0.0f;
float prev_lpg   = 0.0f;

// ─── Class Names ──────────────────────────────────────────────────────────────
const char* CLASS_NAMES[] = {"NORMAL", "FIRE", "GAS_LEAK", "INTRUSION"};

// =============================================================================
// Helpers
// =============================================================================

// Compute MQ-2 sensor resistance RS (kΩ) from raw 12-bit ADC value
// RS = RL * (VCC - Vout) / Vout
float mq2RS(int raw) {
  float vout = raw * (VCC / 4095.0f);
  if (vout < 0.001f) vout = 0.001f;  // avoid divide-by-zero
  return MQ2_RL_KOHM * (VCC - vout) / vout;
}

// Estimate ppm using a log-log linear curve: ppm = 10^((log10(ratio)-b)/m)
// Curve coefficients come from the MQ-2 datasheet sensitivity graph (Fig.3)
//   CO :    slope=-0.770, intercept=1.693  (Rs/R0 range ~1..10 → 50..500 ppm)
//   LPG:    slope=-0.473, intercept=1.628  (Rs/R0 range ~0.3..1 → 200..5000 ppm)
//   Smoke:  slope=-0.570, intercept=1.640  (Rs/R0 range ~0.5..1.5 → 100..1500 ppm)
float ppmFromCurve(float ratio, float slope, float intercept) {
  if (ratio <= 0.0f) return 0.0f;
  return pow(10.0f, (log10(ratio) - intercept) / slope);
}

inline float normPPM(float ppm, float ceiling) {
  return constrain(ppm / ceiling, 0.0f, 1.0f);
}

inline float mapNorm(float v, float lo, float hi) {
  if (hi <= lo) return 0.0f;
  float n = (v - lo) / (hi - lo);
  return constrain(n, 0.0f, 1.0f);
}

float rollingMean(float* buf, int count) {
  float s = 0;
  for (int i = 0; i < count; i++) s += buf[i];
  return s / count;
}

float rollingStd(float* buf, int count) {
  float mean = rollingMean(buf, count);
  float sq   = 0;
  for (int i = 0; i < count; i++) sq += (buf[i] - mean) * (buf[i] - mean);
  return sqrt(sq / count);
}

// =============================================================================
// Hardware self-test — called once at boot before anything else.
// Each LED turns on for 1 second individually, then buzzer beeps twice.
// Watch the serial monitor AND the hardware — if any LED/buzzer doesn't
// respond here, it's a wiring problem, not a code problem.
// =============================================================================
void hardwareSelfTest() {
  Serial.println("========================================");
  Serial.println("  HARDWARE SELF-TEST");
  Serial.println("========================================");

  Serial.print("  Green  LED (GPIO "); Serial.print(LED_GREEN);  Serial.print(") ... ");
  digitalWrite(LED_GREEN, HIGH);
  delay(1000);
  digitalWrite(LED_GREEN, LOW);
  Serial.println("done");

  Serial.print("  Yellow LED (GPIO "); Serial.print(LED_YELLOW); Serial.print(") ... ");
  digitalWrite(LED_YELLOW, HIGH);
  delay(1000);
  digitalWrite(LED_YELLOW, LOW);
  Serial.println("done");

  Serial.print("  Red    LED (GPIO "); Serial.print(LED_RED);    Serial.print(") ... ");
  digitalWrite(LED_RED, HIGH);
  delay(1000);
  digitalWrite(LED_RED, LOW);
  Serial.println("done");

  Serial.print("  Buzzer    (GPIO "); Serial.print(BUZZER_PIN); Serial.print(") ... ");
  digitalWrite(BUZZER_PIN, HIGH); delay(300);
  digitalWrite(BUZZER_PIN, LOW);  delay(200);
  digitalWrite(BUZZER_PIN, HIGH); delay(300);
  digitalWrite(BUZZER_PIN, LOW);
  Serial.println("done");

  Serial.println("  All outputs tested. Check hardware if any failed.");
  Serial.println("========================================");
  Serial.println();
}

// Turn all alert outputs off
void alertOff() {
  digitalWrite(LED_GREEN,  LOW);
  digitalWrite(LED_YELLOW, LOW);
  digitalWrite(LED_RED,    LOW);
  digitalWrite(BUZZER_PIN, LOW);
}

// NORMAL — green steady on, everything else off, no buzzer
// Called every loop so green stays continuously lit during normal state
void alertNormal() {
  digitalWrite(LED_GREEN,  HIGH);
  digitalWrite(LED_YELLOW, LOW);
  digitalWrite(LED_RED,    LOW);
  digitalWrite(BUZZER_PIN, LOW);
}

// FIRE — red LED rapid blink + buzzer, 100ms × 5 (1 second total)
void alertFire() {
  digitalWrite(LED_GREEN, LOW);
  for (int i = 0; i < 5; i++) {
    digitalWrite(LED_RED,    HIGH);
    digitalWrite(BUZZER_PIN, HIGH);
    delay(100);
    digitalWrite(LED_RED,    LOW);
    digitalWrite(BUZZER_PIN, LOW);
    delay(100);
  }
}

// GAS_LEAK — yellow LED slow blink + buzzer, 500ms on / 700ms off × 3
void alertGasLeak() {
  digitalWrite(LED_GREEN, LOW);
  digitalWrite(LED_RED,   LOW);
  for (int i = 0; i < 3; i++) {
    digitalWrite(LED_YELLOW, HIGH);
    digitalWrite(BUZZER_PIN, HIGH);
    delay(500);
    digitalWrite(LED_YELLOW, LOW);
    digitalWrite(BUZZER_PIN, LOW);
    delay(700);
  }
}

// INTRUSION — yellow + red blink together + 2 short buzzer beeps
void alertIntrusion() {
  digitalWrite(LED_GREEN, LOW);
  for (int i = 0; i < 2; i++) {
    digitalWrite(LED_YELLOW, HIGH);
    digitalWrite(LED_RED,    HIGH);
    digitalWrite(BUZZER_PIN, HIGH);
    delay(200);
    digitalWrite(LED_YELLOW, LOW);
    digitalWrite(LED_RED,    LOW);
    digitalWrite(BUZZER_PIN, LOW);
    delay(200);
  }
}

void triggerAlert(int prediction) {
  switch (prediction) {
    case 0: alertNormal();    break;  // NORMAL
    case 1: alertFire();      break;  // FIRE
    case 2: alertGasLeak();   break;  // GAS_LEAK
    case 3: alertIntrusion(); break;  // INTRUSION
    default: alertOff();      break;
  }
}

// Auto-calibrate R0 by averaging RS over CALIB_SAMPLES readings in clean air.
// Keep the room ventilated and free of gas/smoke when powering on.
void calibrateMQ2() {
  Serial.println("----------------------------------------");
  Serial.println("  MQ-2 CALIBRATION — ensure clean air!");
  Serial.printf ("  Sampling %d times, 1 s apart...\n", CALIB_SAMPLES);

  // Flash yellow LED during calibration
  double rsSum = 0;
  for (int i = 0; i < CALIB_SAMPLES; i++) {
    int raw = analogRead(MQ2_PIN);
    float rs = mq2RS(raw);
    rsSum += rs;
    Serial.printf("  [%2d/%d] raw=%4d  RS=%.2f kΩ\n", i+1, CALIB_SAMPLES, raw, rs);
    digitalWrite(LED_YELLOW, (i % 2 == 0) ? HIGH : LOW);
    delay(CALIB_INTERVAL_MS);
  }
  digitalWrite(LED_YELLOW, LOW);

  float rsAvg = (float)(rsSum / CALIB_SAMPLES);
  mq2_R0 = rsAvg / MQ2_CLEAN_RS_R0;

  Serial.printf("  RS avg = %.2f kΩ\n", rsAvg);
  Serial.printf("  R0     = %.2f kΩ  (stored)\n", mq2_R0);
  Serial.println("  Calibration complete.");
  Serial.println("----------------------------------------");
  Serial.println();

  // Two confirmation beeps
  for (int i = 0; i < 2; i++) {
    digitalWrite(LED_GREEN,  HIGH);
    digitalWrite(BUZZER_PIN, HIGH); delay(100);
    digitalWrite(LED_GREEN,  LOW);
    digitalWrite(BUZZER_PIN, LOW);  delay(100);
  }
}

void printSep() { Serial.println("----------------------------------------"); }
// =============================================================================
void setup() {
  Serial.begin(115200);
  delay(1000);

  dht.begin();

  pinMode(MQ2_DO_PIN,   INPUT);
  pinMode(FLAME_DO_PIN, INPUT);
  pinMode(IR_PIN,       INPUT);
  pinMode(LED_GREEN,    OUTPUT);
  pinMode(LED_YELLOW,   OUTPUT);
  pinMode(LED_RED,      OUTPUT);
  pinMode(BUZZER_PIN,   OUTPUT);
  alertOff();

  Serial.println("========================================");
  Serial.println("  ESP32 Sensor → XGBoost Classifier");
  Serial.println("  NORMAL / FIRE / GAS_LEAK / INTRUSION");
  Serial.println("========================================");
  Serial.println();

  hardwareSelfTest();

  calibrateMQ2();

  Serial.println("Sensor warmup complete. Starting loop.");
  Serial.println();

  // Pre-fill rolling buffers with a quiet baseline
  // so the model doesn't see garbage on the first samples.
  float h0 = dht.readHumidity();
  float t0 = dht.readTemperature();
  if (isnan(t0)) t0 = 25.0f;
  if (isnan(h0)) h0 = 50.0f;
  float t0n = mapNorm(t0, TEMP_MIN, TEMP_MAX);
  for (int i = 0; i < WINDOW_SIZE; i++) {
    co_buf[i]    = 0.02f;
    smoke_buf[i] = 0.02f;
    temp_buf[i]  = t0n;
    lpg_buf[i]   = 0.02f;
  }
  prev_temp = t0n;
}

// =============================================================================
// Main Loop
// =============================================================================
void loop() {
  // ── 1. Read raw sensors ────────────────────────────────────────────────────
  float humidity = dht.readHumidity();
  float tempC    = dht.readTemperature();

  int   mq2Raw   = analogRead(MQ2_PIN);
  // IR obstacle sensor: active LOW (LOW = motion/object detected)
  // If using PIR HC-SR501/HC-SR505: change == LOW to == HIGH
  bool  motionIR = (digitalRead(IR_PIN) == LOW);
  bool  flameDO  = (digitalRead(FLAME_DO_PIN)== LOW);
  int   flameRaw = analogRead(FLAME_PIN);

  // Guard against DHT read failure
  if (isnan(humidity)) humidity = 50.0f;
  if (isnan(tempC))    tempC    = 25.0f;

  // ── 2. Normalise ───────────────────────────────────────────────────────────
  float nTemp     = mapNorm(tempC,    TEMP_MIN, TEMP_MAX);
  float nHumidity = mapNorm(humidity, HUMIDITY_MIN, HUMIDITY_MAX);

  // Compute RS and RS/R0 ratio for MQ-2
  float rs    = mq2RS(mq2Raw);
  float ratio = (mq2_R0 > 0.0f) ? rs / mq2_R0 : 1.0f;

  // Convert RS/R0 to ppm using datasheet sensitivity curves, then normalise
  float nCO    = normPPM(ppmFromCurve(ratio, -0.770f, 1.693f), CO_PPM_MAX);
  float nLPG   = normPPM(ppmFromCurve(ratio, -0.473f, 1.628f), LPG_PPM_MAX);
  float nSmoke = normPPM(ppmFromCurve(ratio, -0.570f, 1.640f), SMOKE_PPM_MAX);

  // Light: flame sensor analog — 4095 = no light (sensor inverted)
  float nLight  = 1.0f - mapNorm((float)flameRaw, 0.0f, FLAME_MAX);
  float nMotion = motionIR ? 1.0f : 0.0f;

  // ── 3. Compute per-sample change (delta from previous sample) ──────────────
  float dCO    = nCO    - prev_co;
  float dSmoke = nSmoke - prev_smoke;
  float dTemp  = nTemp  - prev_temp;
  float dLPG   = nLPG   - prev_lpg;

  prev_co    = nCO;
  prev_smoke = nSmoke;
  prev_temp  = nTemp;
  prev_lpg   = nLPG;

  // ── 4. Update rolling buffers ──────────────────────────────────────────────
  co_buf[buf_index]    = nCO;
  smoke_buf[buf_index] = nSmoke;
  temp_buf[buf_index]  = nTemp;
  lpg_buf[buf_index]   = nLPG;

  buf_index = (buf_index + 1) % WINDOW_SIZE;
  if (buf_index == 0) buf_full = true;
  int count = buf_full ? WINDOW_SIZE : (buf_index == 0 ? WINDOW_SIZE : buf_index);

  // ── 5. Rolling statistics ──────────────────────────────────────────────────
  float coMean    = rollingMean(co_buf,    count);
  float smokeMean = rollingMean(smoke_buf, count);
  float tempMean  = rollingMean(temp_buf,  count);
  float lpgMean   = rollingMean(lpg_buf,   count);

  float coStd     = rollingStd(co_buf,    count);
  float smokeStd  = rollingStd(smoke_buf, count);
  float tempStd   = rollingStd(temp_buf,  count);
  float lpgStd    = rollingStd(lpg_buf,   count);

  // ── 6. Build feature vector ────────────────────────────────────────────────
  float features[N_FEATURES] = {
    nCO,        // [0]  co
    nHumidity,  // [1]  humidity
    nLight,     // [2]  light
    nLPG,       // [3]  lpg
    nMotion,    // [4]  motion
    nSmoke,     // [5]  smoke
    nTemp,      // [6]  temp
    dCO,        // [7]  co_change
    dSmoke,     // [8]  smoke_change
    dTemp,      // [9]  temp_change
    dLPG,       // [10] lpg_change
    coMean,     // [11] co_rolling_mean
    smokeMean,  // [12] smoke_rolling_mean
    tempMean,   // [13] temp_rolling_mean
    lpgMean,    // [14] lpg_rolling_mean
    coStd,      // [15] co_rolling_std
    smokeStd,   // [16] smoke_rolling_std
    tempStd,    // [17] temp_rolling_std
    lpgStd      // [18] lpg_rolling_std
  };

  // ── 7. Run inference + rule-based guard ───────────────────────────────────
  //
  // Feature importance from training:
  //   motion 0.65 | co 0.18 | temp 0.17 | everything else ~0.00
  //
  // Priority order: FIRE (1) > GAS_LEAK (2) > INTRUSION (3) > NORMAL (0)
  // If multiple conditions trigger simultaneously, highest priority wins.

  int   prediction = classifier.predict(features);
  const char* reason = "model";

  // Rule 1 — Flame sensor DO is unambiguous: always FIRE, highest priority.
  // Checked first — even if motion is also active, fire wins.
  if (flameDO) {
    prediction = 1;
    reason = "flame sensor override";
  }

  // Rule 2 — GAS_LEAK takes priority over INTRUSION.
  // If model says INTRUSION but MQ-2 is elevated with no flame, it's a gas leak.
  else if (prediction == 3 && nCO > 0.15f) {
    prediction = 2;
    reason = "CO elevated → GAS_LEAK over INTRUSION";
  }

  // Rule 3 — Motion drives INTRUSION. IR sensor on GPIO 27 is active LOW
  // (LOW = object/person detected). If motion seen but model said NORMAL,
  // override to INTRUSION — but only if no gas hazard is present.
  else if (!motionIR && prediction == 0) {
    // motionIR == false means pin is LOW == motion detected (active LOW sensor)
    prediction = 3;
    reason = "motion detected (active LOW) → INTRUSION";
  }

  // Rule 4 — No motion and no flame: suppress false INTRUSION predictions.
  else if (motionIR && prediction == 3) {
    // motionIR == true means pin is HIGH == no motion
    prediction = 0;
    reason = "no motion → downgraded to NORMAL";
  }

  // ── 8. Serial output ───────────────────────────────────────────────────────
  printSep();
  Serial.printf("Time     : %lu ms\n", millis());
  printSep();

  Serial.println("[DHT11]");
  Serial.printf("  Temp      : %.1f C   Humidity : %.1f %%\n", tempC, humidity);

  Serial.println("[MQ-2]");
  Serial.printf("  Raw ADC   : %d / 4095   Voltage : %.2f V\n",
                mq2Raw, mq2Raw * (VCC / 4095.0f));
  Serial.printf("  RS=%.2f kΩ   R0=%.2f kΩ   RS/R0=%.3f\n", rs, mq2_R0, ratio);
  Serial.printf("  CO: %.1f ppm (%.3f)   LPG: %.1f ppm (%.3f)   Smoke: %.1f ppm (%.3f)\n",
                ppmFromCurve(ratio,-0.770f,1.693f), nCO,
                ppmFromCurve(ratio,-0.473f,1.628f), nLPG,
                ppmFromCurve(ratio,-0.570f,1.640f), nSmoke);

  Serial.println("[Flame sensor]");
  Serial.printf("  Raw ADC   : %d   Light norm : %.3f   DO : %s\n",
                flameRaw, nLight, flameDO ? "FLAME DETECTED" : "clear");

  Serial.println("[IR / PIR sensor]");
  Serial.printf("  Motion    : %s\n", motionIR ? "DETECTED" : "none");

  printSep();
  Serial.println("[Feature importance snapshot]");
  Serial.printf("  motion=%.3f  co=%.3f  temp=%.3f  (rolling features ~0)\n",
                nMotion, nCO, nTemp);

  printSep();
  Serial.printf(">>> PREDICTION : %-10s  [%s] <<<\n",
                CLASS_NAMES[prediction], reason);
  printSep();
  Serial.println();

  // ── 9. Alert outputs (LEDs + buzzer) ─────────────────────────────────────
  triggerAlert(prediction);

  delay(SAMPLE_INTERVAL_MS);
}
