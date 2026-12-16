
import os
import time
import serial
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime

def connect_arduino(port):
    arduino = serial.Serial(port, 115200, timeout=0.1)
    time.sleep(2)
    arduino.reset_input_buffer()
    return arduino


def read_command(arduino):
    return arduino.readline().decode(errors="replace").strip()


def save_data(data, filepath):
    if not data:
        return

    df = pd.DataFrame(
        data,
        columns=["time_s", 'timestamp', "voltage_V", "current_uA"]
    )

    df.to_csv(filepath, mode="a", header=False, index=False)
    data.clear()

def collect_measurement(line, data, last_time):
    parts = line.split(",")

    if len(parts) != 3:
        return last_time

    try:
        time_ms = int(parts[0])
        voltage = float(parts[1])
        current = float(parts[2])
    except ValueError:
        return last_time

    # Ignore repeated or out-of-order timestamps
    if last_time is not None and time_ms <= last_time:
        return last_time

    timestamp = datetime.now().isoformat(timespec="milliseconds")
    data.append([time_ms / 1000, timestamp, voltage, current])

    return time_ms


def send_command(arduino, command):
    arduino.write(f"{command}\n".encode())
    arduino.flush()
    #print(f"Sent: {command}")

def set_voltage(arduino, voltage, duration_ms):
    command = f"V{voltage},{duration_ms}"
    send_command(arduino, command)

def record_data(arduino, data, last_time, duration_s):
    start = time.monotonic()

    while time.monotonic() - start < duration_s:
        line = read_command(arduino)

        if not line:
            continue

        if line in ("BUSY", "ERROR,OVERFLOW"):
            raise RuntimeError(f"Arduino error: {line}")

        if line in ("STARTED", "DONE", "STOPPED"):
            #print(f"Received: {line}")
            continue

        last_time = collect_measurement(line, data, last_time)

    return last_time

def plot_data(filepath):
    df = pd.read_csv(filepath)

    if df.empty:
        #print("No measurements recorded.")
        return

    df = df.sort_values("time_s")

    # Relative time starting at zero
    df["time_s"] = df["time_s"] - df["time_s"].iloc[0]

    fig, ax = plt.subplots(2, 1, figsize=(10, 6), sharex=True)

    sns.lineplot(
        data=df,
        x="time_s",
        y="voltage_V",
        ax=ax[0],
        linewidth=2
    )

    sns.lineplot(
        data=df,
        x="time_s",
        y="current_uA",
        ax=ax[1]
    )

    ax[0].set_ylabel("Voltage (V)")
    ax[1].set_ylabel("Current (µA)")
    ax[1].set_xlabel("Time (s)")

    plt.tight_layout()


def main(
    port="/dev/cu.usbmodem1101",
    voltage_v=1.0,
    voltage_v_off = 0.0,
    start_off_s = 5.0,
    end_off_s = 5.0, 
    period_s=10.0,
    pulse_duration_s=1.0,
    num_pulses=6,
    current_savepath=None):
    
    # check if file exists and ask user if they want to overwrite it
    if os.path.exists(current_savepath):
        print(f'Error: {current_savepath} already exists. Overwrite it? (y/n)')
        choice = input().strip().lower()
        if choice != 'y':
            raise SystemExit(0)

    # verify parameters are valid
    if not 0 < pulse_duration_s < period_s:
        raise ValueError("Pulse duration must be positive and less than the period.")

    if not isinstance(num_pulses, int) or num_pulses < 0:
        raise ValueError("Number of pulses must be a positive integer.")

    # initialize data, arduino, and vars
    pd.DataFrame(columns=["time_s", 'timestamp', "voltage_V", "current_uA"]).to_csv(
        current_savepath, index=False)
    arduino = connect_arduino(port)
    print("Connected to Arduino")
    data, last_time = [], None
    pulse_duration_ms = int(pulse_duration_s * 1000)
    start_off_ms = int(start_off_s * 1000)
    end_off_ms = int(end_off_s * 1000)


    try:
        # tell arduino resting voltage
        send_command(arduino, f"REST,{voltage_v_off}")

        # run the intial pause
        set_voltage(arduino, voltage_v_off, start_off_ms)
        last_time = record_data(arduino, data, last_time, duration_s=start_off_s)
        save_data(data, current_savepath)

        # run the pulse sequence
        for pulse in range(num_pulses):
            set_voltage(arduino, voltage_v, pulse_duration_ms)
            last_time = record_data(arduino, data, last_time, duration_s = period_s)
            save_data(data, current_savepath)

        # run the final pause
        set_voltage(arduino, voltage_v_off, end_off_ms)
        last_time = record_data(arduino, data, last_time, duration_s=end_off_s)
        save_data(data, current_savepath)
        
    finally:
        try:
            send_command(arduino, "STOP")
        finally:
            save_data(data, current_savepath)
            arduino.close()
    return current_savepath


if __name__ == "__main__":
    '''
    before running, upload the sketch to the arduino and make sure the port is correct in the IDE. 
    You can find the port in the Arduino IDE under the dropdown in the top left.
    '''

    CURRENT_SAVEPATH = "/Users/alexandra/Desktop/ph_control_algorithm/voltage.csv" #where to save the voltage/current data
    PLOT_SAVEPATH = CURRENT_SAVEPATH.replace('.csv', '.jpg') #the plot data will be saved in the same dir as the current with the same name but with a .jpg extension

    VOLTAGE_V = 1.0 # voltage strength in volts
    VOLTAGE_OFF = -0.5 #voltage when pulse is not on 
    
    START_OFF_S = 10.0 # number of seconds to wait with voltage_off until starting pulses
    END_OFF_S = 10.0 # number of seconds to wait with voltage_off after pulses are done
        
    PERIOD_S = 10.0 # time between start of each pulse in seconds
    PULSE_DURATION_S = 1.0 # duration of each pulse in seconds
    NUM_PULSES = 6 # number of pulses to send
    
    PORT = "/dev/cu.usbmodem1401"  # Update this to your Arduino's port, you can find the port in the Arduino IDE

    main(current_savepath=CURRENT_SAVEPATH, voltage_v=VOLTAGE_V, voltage_v_off= VOLTAGE_OFF, 
         start_off_s = START_OFF_S, end_off_s = END_OFF_S, period_s=PERIOD_S, pulse_duration_s=PULSE_DURATION_S, num_pulses=NUM_PULSES, port=PORT)
    plot_data(CURRENT_SAVEPATH)
    plt.savefig(PLOT_SAVEPATH)
