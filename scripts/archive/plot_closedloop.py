import seaborn as sns
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path


def plot_radius_over_time(
    radius_df, voltage_df, radius_col,
    ph_thresh=None, target_radius=None,
    time_col='time_m', title=None
):
    radius_df = radius_df.copy()
    radius_df[radius_col] = radius_df[radius_col].fillna(0)

    fig, ax = plt.subplots(3, 1, figsize=(4, 3), sharex=True)

    sns.lineplot(data=radius_df, x=time_col, y=radius_col, ax=ax[0])
    sns.lineplot(data=voltage_df, x=time_col, y='voltage_V', ax=ax[1])
    sns.lineplot(data=voltage_df, x=time_col, y='current_uA', ax=ax[2])

    if target_radius is not None:
        ax[0].axhline(
            y=float(target_radius),
            color='r',
            linestyle='--',
            label=f'Target: {target_radius} mm'
        )
        ax[0].legend()

    ax[0].set_ylabel(rf'Radius (mm)', fontsize = 8)#, $\Delta$ pH < {ph_thresh}')
    ax[1].set_ylabel('Voltage (V)', fontsize = 7)
    ax[2].set_ylabel('Current (µA)', fontsize = 7)
    ax[2].set_xlabel('Time (min)', fontsize = 7)

    for a in ax:
        a.grid(alpha=0.2)

    fig.suptitle(title)
    fig.tight_layout()

    return fig, ax


def plot_profile_over_time(profile_df, time_col='time_m', title=None):
    fig, ax = plt.subplots(figsize=(4, 3))

    groups = profile_df.groupby(time_col)
    cmap = plt.get_cmap('viridis', groups.ngroups)

    for i, (t, group) in enumerate(groups):
        group = group.sort_values('distance_mm')

        ax.plot(
            group['distance_mm'],
            group['delta_ph'],
            color=cmap(i),
            label=f'{t:.1f}'
        )

    ax.set_xlabel('Distance (mm)')
    ax.set_ylabel(r'$\Delta$ pH')
    ax.set_title(title)
    ax.legend(title='Time (min)', fontsize = 6, loc = 'upper right')

    fig.tight_layout()
    return fig, ax
if __name__ == '__main__':

    closed_loop_control_dir = Path(
        '/Users/alexandra/Library/CloudStorage/Dropbox/'
        'ARO Engineering Consciousness/Data/ClosedLoop_Test/'
    )

    for test in [6]:

        output_dir = (
            closed_loop_control_dir / '121526'
            / f'Test{test}' / 'Output'
        )

        # Load data
        radius_df = pd.read_csv(output_dir / 'radius_data.csv')
        voltage_df = pd.read_csv(output_dir / 'voltage_data.csv')
        control_df = pd.read_csv(output_dir / 'control_data.csv')
        profile_df = pd.read_csv(output_dir / 'ph_profile_data.csv')

        # Convert time to minutes
        for df in [radius_df, voltage_df, profile_df]:
            df['time_m'] = df['time_s'] / 60

        voltage_df['time_m'] -= voltage_df['time_m'].min()
        #profile_df['time_m'] *= 2 #* REMOVE LATERRRR

        # Extract experiment parameters
        radius_col = next(
            (col for col in radius_df.columns
             if col.startswith('radius_')),
            None
        )


        ph_thresh = float(radius_col.replace('radius_', ''))
        target_radius = control_df['target_radius'].iloc[0]

        # Plot closed-loop control
        plot_radius_over_time(
            radius_df,
            voltage_df,
            radius_col,
            ph_thresh=ph_thresh,
            target_radius=target_radius,
            title=rf'Test {test}, $\Delta$ pH < {ph_thresh}'
        )
        plt.savefig(output_dir / f'Test{test}_closed_loop_control.jpg')

        bin_width = 0.1  # mm

        profile_df['distance_mm'] = (profile_df['distance_mm'] / bin_width).round() * bin_width

        profile_df = (profile_df.groupby(['time_m', 'distance_mm'], as_index=False)['delta_ph'].mean())
        # Plot spatial profiles
        plot_profile_over_time(profile_df, title=f'Test {test}: Spatial pH profiles')
        plt.savefig(output_dir / f'Test{test}_spatial_profiles.jpg')
