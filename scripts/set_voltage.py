
import os
import time
import serial
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns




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
        columns=["time_s", "voltage_V", "current_uA"]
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

    data.append([time_ms / 1000, voltage, current])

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
        ax=ax[0]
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
    plt.show()


def main(
    port="/dev/cu.usbmodem1101",
    current_savepath=None):


    

    # initialize data, arduino, and vars
    pd.DataFrame(columns=["time_s", "voltage_V", "current_uA"]).to_csv(
        current_savepath, index=False)
    arduino = connect_arduino(port)
    print("Connected to Arduino")
    data, last_time = [], None

    try:
        # First pulse
        set_voltage(arduino, 1.0, 1000)
        #* this is basically time.sleep(1.5) while the arduino runs for 1000 ms with V = 1
        last_time = record_data(arduino, data, last_time, duration_s=1.5)
        save_data(data, current_savepath)

        # Second pulse
        set_voltage(arduino, 2.0, 2000)
        last_time = record_data(arduino, data, last_time, duration_s=2.5)
        save_data(data, current_savepath)

    finally:
        try:
            send_command(arduino, "STOP")
            last_time = record_data(arduino, data, last_time, duration_s=2.5)
        finally:
            save_data(data, current_savepath)
            arduino.close()
    return current_savepath


if __name__ == "__main__":
    current_savepath = (
        "/Users/alexandra/Desktop/"
        "ph_control_algorithm/voltage.csv"
    )

    main(current_savepath=current_savepath)
    plot_data(current_savepath)
