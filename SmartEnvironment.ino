#include "sensors.h"
#include "config.h"

float sensorData[SENSOR_COUNT];

void setup()
{
    Serial.begin(115200);

    initSensors();

    Serial.println("Smart Environment Monitoring System Started");
}

void loop()
{
    readSensors(sensorData);

    Serial.print("Temperature: ");
    Serial.print(sensorData[0]);
    Serial.print(" C  ");

    Serial.print("Humidity: ");
    Serial.print(sensorData[1]);
    Serial.print(" %  ");

    Serial.print("Gas: ");
    Serial.print(sensorData[2]);
    Serial.print("  ");

    Serial.print("Flame: ");
    Serial.print(sensorData[3]);
    Serial.print("  ");

    Serial.print("Motion: ");
    Serial.println(sensorData[4]);

    delay(2000);
}