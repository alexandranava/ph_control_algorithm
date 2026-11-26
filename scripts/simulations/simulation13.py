import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ph_segmentation import *
from simulate import * 

sim_save_dir = '/Users/alexandra/Desktop/ph_control_algorithm/data/simulations/'
gif_save_path = sim_save_dir + 'sim13.gif'
area_save_path = sim_save_dir + 'area_sim13.jpg'


# Simulation parameters [s]
dt, duration = 0.5, 600
sigma = 0.1
D = 0.0093  # mm^2/s, H+ in 1% agarose
k_V = 0.15

# target
ph_change_targets:list = [-1, -.5, -0.2, -.1]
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
    if 0 <= t < 20:
        voltage = 1.0
    elif 45<= t< 65:
        voltage = 1.0
    elif 90<=t<110:
        voltage = 1.0
    elif 135<=t<155:
        voltage = 1.0
    elif 180<=t<200:
        voltage = 1.0
    elif 225<=t<245:
        voltage = 1.0
    elif 270<=t<290:
        voltage = 1.0
    else:
        voltage = -0.0

    # Advance simulation
    ph = simulation_step(c, eq, source, profile, voltage, dt, k_V)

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
