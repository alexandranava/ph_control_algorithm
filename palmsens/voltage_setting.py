'''
PalmSens4 voltage control, cross-platform (Windows / macOS / Linux) via pypalmsens.
Port of the Windows-only pspython helpers: same functional style, module-level manager.

    import voltage_setting as vs
    vs.set_voltage(1.2)     # connects + enables cell on first call; voltage is held by the hardware
    vs.set_voltage(-1.0)
    vs.disconnect()         # also runs automatically on exit (atexit)

Mac setup: see SETUP_mac.txt  (Python 3.11-3.13, .NET runtime 10, pip install pypalmsens)
'''

import atexit

import pypalmsens as ps

CURRENT_RANGE = "1mA"     # same 1 mA range as the old get_current_range(7)

manager = None


def ensure_connected():
    global manager
    if manager is not None:
        return
    # ftdi=False: the PalmSens4 talks over serial on mac/linux, so skip the FTDI driver probe
    instruments = ps.discover(ftdi=False, ignore_errors=True)
    if not instruments:
        raise ConnectionError("no PalmSens instrument found (plugged in? PSTrace closed?)")
    print("connecting to " + instruments[0].name)
    manager = ps.InstrumentManager(instruments[0])
    manager.connect()
    print("connection established")
    manager.set_current_range(CURRENT_RANGE)
    manager.set_cell(True)
    print("cell enabled")
    atexit.register(disconnect)


def set_voltage(volt):
    ensure_connected()
    manager.set_potential(volt)
    print(f"set potential to {volt:.3f} V   current = {manager.read_current():.3f} uA")


def disconnect():
    global manager
    if manager is None:
        return
    try:
        manager.set_potential(0.0)
        manager.set_cell(False)
        print("cell disabled")
    finally:
        manager.disconnect()
        print("disconnected")
        manager = None
