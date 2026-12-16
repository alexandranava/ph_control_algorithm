import numpy as np
import fipy as fp
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
import pandas as pd 
from ph_segmentation import * 
import seaborn as sns
from matplotlib.ticker import MultipleLocator

def initialize(sigma, D, Lx =10, Ly=10, nx = 101, ny = 101, center = (5, 5), initial_ph = 5.5):

    # Create mesh
    mesh = fp.Grid2D(nx=nx, ny=ny, dx=Lx/nx, dy=Ly/ny)

    # Initialize pH
    c = fp.CellVariable(mesh=mesh, value=initial_ph, hasOld=True)

    # Boundary conditions
    c.constrain(initial_ph, mesh.exteriorFaces)

    # Gaussian source profile
    x, y = mesh.cellCenters.value

    r2 = (x - center[0])**2 + (y - center[1])**2

    profile = np.exp(-r2 / (2 * sigma**2))
    profile /= np.sum(profile * mesh.cellVolumes)

    # Initialize source
    source = fp.CellVariable(mesh=mesh, value=0.0)

    # Define PDE
    eq = fp.TransientTerm() == fp.DiffusionTerm(coeff=D) + source

    return c, eq, source, profile

def simulation_step(c, eq, source, profile, voltage, dt, k_V, leak=1e-4):

    source.setValue(-k_V * voltage * profile + leak * profile)

    c.updateOld()
    eq.solve(var=c, dt=dt)

    return c.value.copy()


def make_gif(frames, times, voltages, Lx, Ly, nx, ny, fps=10, filename="simulation.gif", label = rf'$\Delta$ pH'):

    frames = np.asarray(frames).reshape(-1, ny, nx)

    fig, ax = plt.subplots(figsize=(6, 5))

    im = ax.imshow(frames[0], origin="lower", extent=[0, Lx, 0, Ly],
                   cmap="RdYlBu", vmin=-5.5, vmax=5.5)

    fig.colorbar(im, ax=ax, label=label)

    ax.set_xlabel("x [mm]")
    ax.set_ylabel("y [mm]")

    def update(i):

        im.set_data(frames[i])
        ax.set_title(f"Time: {times[i]:.1f} s | Voltage: {voltages[i]:.2f} V")

    ani = FuncAnimation(fig, update, frames=len(frames), interval=1000/fps)

    ani.save(filename, writer=PillowWriter(fps=fps))

    plt.close(fig)

    print(f"GIF saved: {filename}")


def simulation_to_df(delta_pH_frames, mesh, center):

    x, y = mesh.cellCenters.value

    distance = np.sqrt((x - center[0])**2 + (y - center[1])**2)

    n_frames, n_cells = delta_pH_frames.shape

    df = pd.DataFrame({
        "i": np.repeat(np.arange(n_frames), n_cells),
        "distance_mm": np.tile(distance, n_frames),
        "delta_ph": delta_pH_frames.flatten()
    })

    return df
if __name__ == "__main__":
    sim_save_dir = '/Users/alexandra/Desktop/ph_control_algorithm/data/simulations/'
    SIM_NUMBER = 60
    gif_save_path = sim_save_dir + f'sim{SIM_NUMBER}.gif'
    area_save_path = sim_save_dir + f'area_sim{SIM_NUMBER}.jpg'
    parameter_save_path = sim_save_dir + f'parameters.csv'
    # Voltage parameters

    # Voltage parameters
    voltage_on = 1.0
    voltage_off = -0.5

    # Pulse parameters [s]
    pulse_duration = 15
    pulse_interval = 60

    if os.path.exists(parameter_save_path):
        existing_df = pd.read_csv(parameter_save_path)
        if str(SIM_NUMBER) in existing_df['sim_number'].values:
            raise ValueError(f"Simulation number {SIM_NUMBER} already exists in {parameter_save_path}. Please choose a different simulation number.")

    # Simulation parameters [s]
    dt, duration = 0.5, 600
    sigma = 0.05
    D, k_V = 0.001, 0.0009
    leak = -5e-3

    df = pd.DataFrame({
        'sim_number': [SIM_NUMBER],
        "dt": [dt],
        "duration": [duration],
        "sigma": [sigma],
        "D": [D],
        "k_V": [k_V],
        "leak": [leak]
    })
    df.to_csv(parameter_save_path, index=False, mode = 'a')

    # target
    ph_change_targets:list = [-.1, -.2, -.5, -1]
    target_colors = {
    -0.1: 'tab:red', -0.2: 'tab:orange', -.5: 'tab:green', -1: 'tab:blue'}

    # Initialize simulation
    initial_ph = 5.5
    c, eq, source, profile = initialize(sigma, D)

    # Store results
    times, frames, voltages = [0.0], [c.value.copy()], [0.0]
    radius_data = [{"time_s": 0.0, **{f"radius_{target}": np.nan for target in ph_change_targets}}]

    # Main loop
    for i, t in enumerate(np.arange(0, duration, dt), start=1):

        # Set voltage
        voltage = voltage_on if t % pulse_interval < pulse_duration else voltage_off

        # Advance simulation
        ph = simulation_step(c, eq, source, profile, voltage, dt, k_V, leak=leak)

        # Save results
        times.append(t + dt)
        frames.append(ph)
        voltages.append(voltage)

        # Calculate change in pH
        delta_ph = ph - initial_ph

        # Measure current radial profile
        df = simulation_to_df(delta_ph[None, :], c.mesh, (5, 5))
        df["i"] = i
        median_df = measure_ph_profile(df, mm_bin=0.1)

        # Measure radius for each pH threshold
        radius_i = {"time_s": t + dt}
        for target in ph_change_targets:
            radius_i[f"radius_{target}"] = threshold_ph(median_df, target, i)
        radius_data.append(radius_i)

    # Convert results to arrays
    times, ph_frames, voltages = np.array(times), np.array(frames), np.array(voltages)

    # Calculate change in pH
    delta_ph_frames = ph_frames - ph_frames[0]
    
    # Create DataFrames
    radius_df = pd.DataFrame(radius_data)

    current_data = pd.DataFrame({
        "time_s": times,
        "voltage_V": voltages,
        "current_uA": np.nan
    })

    # Convert seconds to minutes for plotting
    radius_df["time_m"] = radius_df["time_s"] / 60
    current_data["time_m"] = current_data["time_s"] / 60

    # Generate GIF
    make_gif(delta_ph_frames[::10], times[::10], voltages[::10], 10, 10, 101, 101, filename=gif_save_path)

    # Plot radius over time
    plot_radius_over_time(radius_df, current_data, time_col="time_m",
                          ph_change_targets=ph_change_targets,
                          target_colors=target_colors)
    plt.savefig(area_save_path)
