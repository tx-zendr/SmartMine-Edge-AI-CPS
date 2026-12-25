// Nano 33 BLE Sense Rev2. Low-rate bench readings only.
#include <Arduino_BMI270_BMM150.h>
#include <Arduino_HS300x.h>

void setup() {
  Serial.begin(115200);
  while (!Serial) delay(10);
  if (!IMU.begin() || !HS300x.begin()) {
    Serial.println("ERROR sensor initialization");
    while (true) delay(1000);
  }
}

void loop() {
  static unsigned long last = 0;
  if (millis() - last < 1000 || !IMU.accelerationAvailable()) return;
  float x, y, z;
  if (!IMU.readAcceleration(x, y, z)) return;
  last = millis();
  Serial.print(last);
  Serial.print(','); Serial.print(x, 5);
  Serial.print(','); Serial.print(y, 5);
  Serial.print(','); Serial.print(z, 5);
  Serial.print(','); Serial.println(HS300x.readTemperature(), 2);
}
