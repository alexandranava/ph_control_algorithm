import os
import sys
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import yaml
from pathlib import Path
from matplotlib.ticker import MultipleLocator
def plot_radius(
    voltage_df, radius_df, radius_plot_path,
    voltage_off=-.5,
    ph_change_targets=[-.1, -.2, -.5, -1],
    target_colors={
        -.1: 'tab:red',
        -.2: 'tab:orange',
        -.5: 'tab:green',
        -1: 'tab:blue'
    },
    time_col='time_m'
):

    fig, ax = plt.subplots(
        2, 1,
        figsize=(3.5, 3),
        sharex=True,
        gridspec_kw={'height_ratios': [1.5, 1]}
    )

    # Plot radii over time
    for target in ph_change_targets:
        sns.lineplot(
            x=time_col,
            y=f'radius_{target}',
            data=radius_df,
            color=target_colors[target],
            ax=ax[0],
            label=rf'$\Delta$pH = {target}',
            errorbar=None,
            linewidth = 2
        )

    # Plot current over time
    voltage_df = voltage_df.sort_values(time_col)

    ax[1].plot(
        voltage_df[time_col],
        voltage_df['current_uA'],
        color='black',
        linewidth=1
    )

    # Identify active voltage intervals
    t = voltage_df[time_col].to_numpy()
    active = ~np.isclose(voltage_df['voltage_V'], voltage_off)

    # Find start and end of each pulse
    starts = np.where(np.diff(active.astype(int), prepend=0) == 1)[0]
    ends = np.where(np.diff(active.astype(int), append=0) == -1)[0]

    # Shade active voltage intervals on both plots
    for start, end in zip(starts, ends):
        for a in ax:
            a.axvspan(
                t[start],
                t[min(end + 1, len(t) - 1)],
                color='darkgrey',
                alpha=0.4,
                lw=0,
                zorder=0
            )

    # Radius plot formatting
    ax[0].set_ylabel('Radius (mm)')
    ax[0].set_ylim([-.1, 5])
    ax[0].legend(loc='upper left', fontsize=6, ncol=2)
    ax[0].set_xlabel('')

    # Current plot formatting
    ax[1].set_ylabel(r'Current ($\mu$A)')
    ax[1].set_ylim([-10, 140])
    ax[1].set_xlabel('Time (min)')


    # Radius ticks
    ax[0].yaxis.set_major_locator(MultipleLocator(1))
    ax[0].yaxis.set_minor_locator(MultipleLocator(0.5))

    # Time ticks
    ax[0].xaxis.set_major_locator(MultipleLocator(2))
    ax[0].xaxis.set_minor_locator(MultipleLocator(0.25))

    # Tick formatting
    ax[0].tick_params(axis='both', which='major', labelsize=9, length=4)
    ax[0].tick_params(axis='both', which='minor', length=2)
    ax[1].tick_params(axis='both', labelsize=9)

    # Grid on top plot only
    ax[0].grid(axis = 'y', which='major', color='gray', alpha=0.4, linewidth=0.6)
    ax[0].grid(axis = 'y', which='minor', color='gray', alpha=0.15, linewidth=0.4)
    ax[0].set_axisbelow(True)
    plt.tight_layout()
    fig.subplots_adjust(hspace=0.1)
    plt.savefig(radius_plot_path)


def plot_profile(
    ph_df,
    time_col='time_m',
    x_col='distance_approx_mm',
    y_col='ph_value',
    x_label='Distance (mm)',
    y_label='pH'#r'$\Delta$pH'
):
    ph_df = ph_df.dropna(subset=[time_col]).copy()

    # Group timestamps by minute
    ph_df['minute'] = np.floor(ph_df[time_col]).astype(int)

    # Select first timestamp of each minute
    selected_times = ph_df.groupby('minute')[time_col].transform('min')

    ph_df = ph_df[ph_df[time_col] == selected_times]

    # Precompute median spatial profiles
    ph_df = (
        ph_df.groupby(['minute', x_col], as_index=False)[y_col]
        .median()
    )

    sns.lineplot(
        x=x_col,
        y=y_col,
        data=ph_df,
        hue='minute',
        estimator=None,
        errorbar=None,
        palette='viridis',
        legend='full',
        linewidth = 2
    )

    plt.xlabel(x_label, fontsize = 12)
    plt.ylabel(y_label, fontsize = 12)
    plt.xticks(fontsize = 12)
    plt.yticks(fontsize = 12)
    plt.ylim([3, 6])
    plt.legend(title='Time (min)', fontsize = 6, loc = 'lower right', ncol = 2)
    plt.grid()

    ax = plt.gca()

    # Major ticks (labeled)
    ax.xaxis.set_major_locator(MultipleLocator(1))
    ax.yaxis.set_major_locator(MultipleLocator(1))

    # Minor ticks (unlabeled)
    ax.xaxis.set_minor_locator(MultipleLocator(0.1))
    ax.yaxis.set_minor_locator(MultipleLocator(0.25))

    ax.grid(which='major', alpha=0.5)
    ax.grid(which='minor', alpha=0.15)
    plt.tight_layout()

    
if __name__ == "__main__":
  exps = ['openloop_20s_HOLD', 'openloop_-1V', 'openloop_15s', 'openloop_20s', 'openloop_10s', 'openloop_30s', 'openloop_1.5v', 'openloop_2v', 'openloop_-1V_round2', 'openloop_-1V', 'openloop_15s'] 
  exps = ['openloop_-1V_round3']


  for exp in exps:
      
      base = Path('/Users/alexandra/Library/CloudStorage/Dropbox/ARO Engineering Consciousness/Data/openloop_testing/')
      output_folder = base / 'plots'
      output_folder.mkdir(parents=True, exist_ok=True)

      images_dir = base / exp / 'images'
      voltage_path = base / exp / f'{exp}_processed.csv'
      radius_path = base / exp / 'data' / 'radius_data.csv'
      ph_profile_path = base / exp / 'data' / 'ph_profile_data.csv'
      plot_output_dir = base /'plots/'
      radius_plot_path = plot_output_dir / f'{exp}_radius_plot.pdf'
      profile_output_path = plot_output_dir/f'{exp}_profiles.pdf'     
      #* plot radius over time 
      voltage_df = pd.read_csv(voltage_path)
      radius_df = pd.read_csv(radius_path)      
      if exp in ['openloop_-1V_round2', 'openloop_-1V']:
        plot_radius(voltage_df, radius_df, radius_plot_path, voltage_off=-1)
      else:
        plot_radius(voltage_df, radius_df, radius_plot_path, voltage_off=-0.5)

      plt.close()
      #* plot profile at the top of each minute
      profile_df = pd.read_csv(
        ph_profile_path,
        usecols=['time_m', 'distance_approx_mm', 'ph_value']
      )

      print(f'Plotting {len(profile_df):,} rows', flush=True)

      plt.figure(figsize=(4, 2.5))
      plot_profile(profile_df)
      plt.savefig(profile_output_path)
      plt.close()

      print(f'Finished {exp}', flush=True)
