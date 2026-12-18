#include <Adafruit_MCP4728.h>
#include <Wire.h>
#include <stdlib.h>
#include <ctype.h>
#include <errno.h>
#include <math.h>
Adafruit_MCP4728 mcp;

// max voltage
float vMax = 5;
float baseVoltage = 0;
char serialBuf[32];
byte serialLen = 0;
// pulse vars
float appliedVoltage = 0.0;
bool pulseActive = false;
unsigned long pulseStart = 0;
unsigned long pulseDuration = 0;
unsigned long lastMeasurement = 0;
unsigned long measurementInterval = 100; //ms
const unsigned long maxPulseDuration = 60000; // 60 seconds in ms
int currSensorPin = A0;
int sensorValue = 0;
float current = 0.0;
bool serialOverflow = false;


void setup() {
  // put your setup code here, to run once:
    Serial.begin(115200); //USB serial communication at 115,200 baud
    pinMode(A0, INPUT); // A0: input pin
    analogReadResolution(12); // analog to digital converter uses 12-bit resolution
    
    // if the DAC is unsuccessfully started 
    if (!mcp.begin()) {
        while (1) {
            Serial.println("DAC not found");
            delay(1000);
        }
    }
    // set initial voltages to 0 
    mcp.setChannelValue(MCP4728_CHANNEL_A, baseVoltage);
    mcp.setChannelValue(MCP4728_CHANNEL_B, baseVoltage);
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
    if (voltage < 0 || voltage > vMax) return;

    int DAC = voltage / vMax * 4095;

    mcp.setChannelValue(MCP4728_CHANNEL_A, DAC);
    mcp.setChannelValue(MCP4728_CHANNEL_B, baseVoltage);

    appliedVoltage = voltage;
}

void startPulse(float voltage, unsigned long duration){
  if (!pulseActive) {
    pulseDuration = duration;
    setVoltage(voltage); 
    pulseStart = millis();
    pulseActive = true;
    Serial.println("STARTED");
  }
  else{
    Serial.println("BUSY");
  }
}

void updatePulse() {
    if (pulseActive) {
      unsigned long currentTime = millis();
        if (currentTime - pulseStart >= pulseDuration){ 
              mcp.setChannelValue(MCP4728_CHANNEL_A, baseVoltage);
              mcp.setChannelValue(MCP4728_CHANNEL_B, baseVoltage);
              appliedVoltage = 0.0;
              pulseActive = false ;
              Serial.println("DONE");
        }
    }
}


float readCurrent(){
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
            } else {
                Serial.println("ERROR,OVERFLOW");
            }

            serialLen = 0;
            serialOverflow = false;
        }
        else if (serialLen < 31) {
          serialBuf[serialLen] = c;
          serialLen++;
      }
        else{
          serialOverflow = true;
        }
    }
  }


void handleCommand(char *cmd) {


    if (strcmp(cmd, "STOP") == 0) {
      stopPulse();
      return;
    }
    // Command format: V2.0,1000
    if (cmd[0] == 'V') {

        // Find comma separating voltage and duration
        char *comma = strchr(cmd, ',');

        if (comma != nullptr) {

            // Parse voltage
            char *voltageEnd;
            float voltage = strtof(cmd + 1, &voltageEnd);

            // Reject invalid voltage format
            if (voltageEnd != comma) {
                return;
            }

            // Reject negative durations
            if (!isdigit(*(comma + 1))) {
                return;
            }

            // Parse duration
            char *endPtr;
            errno = 0;
            unsigned long duration = strtoul(comma + 1, &endPtr, 10);

            if (errno == ERANGE) {
                return;
            }
            // Validate voltage and duration
            if (voltage > 0 && voltage < vMax && isfinite(voltage) &&
                duration > 0 && duration <= maxPulseDuration &&
                *endPtr == '\0') {

                startPulse(voltage, duration);
            }
        }
    }
}


void stopPulse() {

    mcp.setChannelValue(MCP4728_CHANNEL_A, baseVoltage);
    mcp.setChannelValue(MCP4728_CHANNEL_B, baseVoltage);

    pulseActive = false; 

    Serial.println("STOPPED");
}