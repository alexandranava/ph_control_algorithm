from ph_segmentation import *
from simulate import *
from set_voltage import *
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from smc_controller import *
import numpy as np 


if __name__ == '__main__':
    SIM_NUMBER = 2
    # Output files
    output_folder = Path(
        '/Users/alexandra/Desktop/ph_control_algorithm/data/closed_loop_simulations/'
    )
    output_folder.mkdir(parents=True, exist_ok=True)

    radius_df_savepath = output_folder / f'radius_data_sim{SIM_NUMBER}.csv'
    voltage_data_path = output_folder / f'voltage_data_sim{SIM_NUMBER}.csv'
    control_data_path = output_folder / f'control_data_sim{SIM_NUMBER}.csv'
    gif_save_path = output_folder / f'simulation_sim{SIM_NUMBER}.gif'
    radius_jpg_savepath = output_folder / f'data_sim{SIM_NUMBER}.jpg'

    # Control parameters
    feedback_interval = 60
    target_radius = 1
    ph_change_target = -.5
    voltage_on = 1.0
    voltage_off = -0.5
    processing_time = 3
    tau_proc = feedback_interval - processing_time
    tau = min(tau_proc, .75*feedback_interval)

    ph_change_targets = [-1, -0.5, -0.2, -0.1]

    # Simulation parameters
    duration_s = 3000
    dt = .5
    sigma = 0.1
    D = 0.001
    k_V = 0.0009
    initial_ph = 5.5
    leak = -5e-3


    # Initialize simulation
    c, eq, source, profile = initialize(sigma, D)

    controller = initialize_smc(
        kappa1=0.005,
        kappa2=0.005,
        rho1=0.005,
        rho2=0.005,
        max_pulse=tau,
        target=target_radius)
    times, frames, voltages = [], [], []
    radius_data, control_data = [], []

    cell_areas = np.asarray(c.mesh.cellVolumes)

    # Initial measurement
    ph = np.full(c.value.shape, initial_ph)

    for t in np.arange(0, duration_s, dt):

        # Feedback every feedback_interval seconds
        if np.isclose(t % feedback_interval, 0):

            delta_ph = ph.flatten() - initial_ph

            radii_i = {}

            for target in ph_change_targets:

                region = delta_ph <= target
                area = np.sum(cell_areas[region])

                radii_i[target] = np.sqrt(area / np.pi)

            radius_data.append({
                'time_s': t,
                **radii_i
            })

            radius_df = pd.DataFrame(radius_data)
            radius_df.to_csv(radius_df_savepath, index=False)

            measured_radius = radii_i[ph_change_target]

            # pulse_length_s = saturated_proportional_controller(
            #     measured_radius,
            #     target=target_radius, phi = 0.2 * target_radius
            # )
            pulse_length_s = controller(
                measured_radius,
                dt=feedback_interval
            )

            pulse_length_s = np.clip(
                pulse_length_s, 0, feedback_interval
            )

            measured_radius = radii_i[ph_change_target]

            control_data.append({
                'time_s': t,
                'measured_radius': measured_radius,
                'error': target_radius - measured_radius,
                'pulse_length_s': pulse_length_s
            })

            print(
                f'Time: {t:.0f}s | '
                f'Radius: {measured_radius:.3f} mm | '
                f'Next pulse: {pulse_length_s:.2f}s'
            )

        # Apply voltage according to controller
        voltage = (
            voltage_on
            if t % feedback_interval < pulse_length_s
            else voltage_off
        )

        # Advance PDE
        ph = simulation_step(
            c, eq, source, profile,
            voltage, dt, k_V, leak = leak
        )

        ph = np.asarray(ph).flatten()

        # Store simulation results
        times.append(t + dt)
        frames.append(ph.copy() - initial_ph)

        voltages.append({
            'time_s': t,
            'voltage': voltage
        })
    # video 
    stride = 5
    make_gif(
        frames=np.asarray(frames)[::stride],
        times=times[::stride],
        voltages=[v['voltage'] for v in voltages][::stride],
        Lx=float(c.mesh.dx) * c.mesh.nx,
        Ly=float(c.mesh.dy) * c.mesh.ny,
        nx=c.mesh.nx,
        ny=c.mesh.ny,
        fps=10,
        filename=str(gif_save_path))



    # Save control and voltage data
    voltage_df = pd.DataFrame(voltages)
    voltage_df.to_csv(voltage_data_path, index=False)

    control_df = pd.DataFrame(control_data)
    control_df.to_csv(control_data_path, index=False)

    fig, ax = plt.subplots(2, 1, figsize=(6, 4), sharex=True)

    sns.lineplot(x='time_s', y='voltage', data=voltage_df, ax=ax[0])
    sns.lineplot(x='time_s', y='measured_radius', data=control_df, ax=ax[1])

    # Target radius
    ax[1].axhline(target_radius, color='black', linestyle='--', label='Target')

    ax[0].set_ylabel('Voltage (V)')
    ax[1].set_ylabel(rf'Radius (mm), $\Delta$pH$<${ph_change_target}')
    ax[1].set_xlabel('Time (s)')
    ax[1].legend()

    plt.tight_layout()
    plt.savefig(radius_jpg_savepath)

    '''
    1. K — Error versus growth rate
    Your sliding surface is
    \[
    s=Ke+\dot e.
    \]

    - Smaller K: gives the derivative greater relative influence. The controller starts reducing actuation earlier when the radius is growing.
    - Larger K: prioritizes reaching the target over slowing down the growth.
    Too small → potentially slow convergence.

    Too large → potentially greater overshoot.

    Units: s⁻¹.
    2. rho — Speed of controller adjustment
    Determines how quickly the controller changes its internal control variable.
    - Smaller rho: slower, gentler adjustments to pulse duration.
    - Larger rho: faster, more aggressive adjustments to pulse duration.
    '''