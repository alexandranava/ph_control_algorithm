
#include <Adafruit_MCP4728.h>
#include <Wire.h>
#include <stdlib.h>
#include <ctype.h>
#include <errno.h>
#include <math.h>

Adafruit_MCP4728 mcp;

// Voltage parameters
float vMax = 5;
float baseVoltage = 0;
float restingVoltage = 0.0;

// Serial variables
char serialBuf[32];
byte serialLen = 0;
bool serialOverflow = false;

// Pulse variables
float appliedVoltage = 0.0;
bool pulseActive = false;
unsigned long pulseStart = 0;
unsigned long pulseDuration = 0;
const unsigned long maxPulseDuration = 60000;

// Measurement variables
unsigned long lastMeasurement = 0;
unsigned long measurementInterval = 100; // ms
int currSensorPin = A0;
int sensorValue = 0;
float current = 0.0;


void setup() {

    Serial.begin(115200);
    pinMode(A0, INPUT);
    analogReadResolution(12);

    // Initialize DAC
    if (!mcp.begin()) {
        while (1) {
            Serial.println("DAC not found");
            delay(1000);
        }
    }

    // Set initial voltage to 0
    setVoltage(0.0);
}


void loop() {

    readSerial();
    updatePulse();

    if (millis() - lastMeasurement >= measurementInterval) {
        readCurrent();
        sendData();
        lastMeasurement = millis();
    }
}


void setVoltage(float voltage) {

    // Validate positive and negative voltages
    if (!isfinite(voltage) || fabs(voltage) > vMax) {
        return;
    }

    int DAC = fabs(voltage) / vMax * 4095;

    if (voltage >= 0) {
        mcp.setChannelValue(MCP4728_CHANNEL_B, baseVoltage);
        mcp.setChannelValue(MCP4728_CHANNEL_A, DAC);
    }
    else {
        mcp.setChannelValue(MCP4728_CHANNEL_A, baseVoltage);
        mcp.setChannelValue(MCP4728_CHANNEL_B, DAC);
    }

    appliedVoltage = voltage;
}


void setRestingVoltage(float voltage) {

    restingVoltage = voltage;

    // Apply immediately if no pulse is active
    if (!pulseActive) {
        setVoltage(restingVoltage);
    }

    Serial.print("REST,");
    Serial.println(restingVoltage, 3);
}


void startPulse(float voltage, unsigned long duration) {

    if (!pulseActive) {

        pulseDuration = duration;
        setVoltage(voltage);
        pulseStart = millis();
        pulseActive = true;

        Serial.println("STARTED");
    }
    else {
        Serial.println("BUSY");
    }
}


void updatePulse() {

    if (pulseActive) {

        unsigned long currentTime = millis();

        if (currentTime - pulseStart >= pulseDuration) {

            // Return to resting voltage instead of zero
            setVoltage(restingVoltage);

            pulseActive = false;

            Serial.println("DONE");
        }
    }
}


float readCurrent() {

    sensorValue = analogRead(currSensorPin);
    current = (float(sensorValue) + 7.3246) / 11.961;

    return current;
}


void sendData() {

    Serial.print(millis());
    Serial.print(",");
    Serial.print(appliedVoltage, 3);
    Serial.print(",");
    Serial.println(current, 2);
}


void readSerial() {

    while (Serial.available() > 0) {

        char c = Serial.read();

        if (c == '\n') {

            serialBuf[serialLen] = '\0';

            if (!serialOverflow) {
                handleCommand(serialBuf);
            }
            else {
                Serial.println("ERROR,OVERFLOW");
            }

            serialLen = 0;
            serialOverflow = false;
        }
        else if (c == '\r') {
            continue;
        }
        else if (serialLen < 31) {
            serialBuf[serialLen] = c;
            serialLen++;
        }
        else {
            serialOverflow = true;
        }
    }
}


void handleCommand(char *cmd) {

    // STOP command
    if (strcmp(cmd, "STOP") == 0) {
        stopPulse();
        return;
    }

    // Resting voltage command
    // Format: REST,-0.5
    if (strncmp(cmd, "REST,", 5) == 0) {

        char *endPtr;
        float voltage = strtof(cmd + 5, &endPtr);

        if (endPtr != cmd + 5 &&
            *endPtr == '\0' &&
            isfinite(voltage) &&
            fabs(voltage) <= vMax) {

            setRestingVoltage(voltage);
        }
        else {
            Serial.println("ERROR,VOLTAGE");
        }

        return;
    }

    // Pulse command
    // Format: V2.0,1000
    if (cmd[0] == 'V') {

        // Find comma separating voltage and duration
        char *comma = strchr(cmd, ',');

        if (comma != nullptr) {

            // Parse voltage
            char *voltageEnd;
            float voltage = strtof(cmd + 1, &voltageEnd);

            // Reject invalid voltage format
            if (voltageEnd == cmd + 1 ||
                voltageEnd != comma) {
                return;
            }

            // Reject negative durations
            if (!isdigit(*(comma + 1))) {
                return;
            }

            // Parse duration
            char *endPtr;
            errno = 0;

            unsigned long duration = strtoul(
                comma + 1, &endPtr, 10
            );

            if (errno == ERANGE) {
                return;
            }

            // Validate voltage and duration
            if (isfinite(voltage) &&
                fabs(voltage) <= vMax &&
                duration > 0 &&
                duration <= maxPulseDuration &&
                *endPtr == '\0') {

                startPulse(voltage, duration);
            }
        }
    }
}


void stopPulse() {

    pulseActive = false;

    // Reset resting voltage
    restingVoltage = 0.0;

    // Return both channels to zero
    setVoltage(0.0);

    Serial.println("STOPPED");
}
