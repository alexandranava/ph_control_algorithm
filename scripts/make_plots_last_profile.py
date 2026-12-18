import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from matplotlib.ticker import MultipleLocator


if __name__ == "__main__":

    exps = [
        'openloop_20s_HOLD',
        'openloop_-1V',
        'openloop_15s',
        'openloop_20s',
        'openloop_10s',
        'openloop_30s',
        'openloop_1.5v',
        'openloop_2v',
        'openloop_-1V_round2'
    ]

    base = Path(
        '/Users/alexandra/Library/CloudStorage/Dropbox/'
        'ARO Engineering Consciousness/Data/openloop_testing/'
    )

    output_folder = base / 'plots'
    output_folder.mkdir(parents=True, exist_ok=True)

    last_profiles = []

    for exp in exps:

        ph_profile_path = base / exp / 'data' / 'ph_profile_data.csv'

        ph_df = pd.read_csv(
            ph_profile_path,
            usecols=['time_m', 'distance_approx_mm', 'ph_value']
        )

        # Select last recorded timestamp
        last_time = ph_df['time_m'].max()

        last_profile = ph_df[ph_df['time_m'] == last_time]

        # Compute median spatial profile
        last_profile = (
            last_profile.groupby('distance_approx_mm', as_index=False)
            ['ph_value'].median()
        )

        last_profile['experiment'] = exp
        last_profiles.append(last_profile)

        print(f'{exp}: final profile at {last_time:.2f} min', flush=True)

    # Combine all final profiles
    combined_df = pd.concat(last_profiles, ignore_index=True)

    # Plot
    fig, ax = plt.subplots(figsize=(5, 3.5))

    sns.lineplot(
        data=combined_df,
        x='distance_approx_mm',
        y='ph_value',
        hue='experiment',
        palette='tab10',
        estimator=None,
        errorbar=None,
        linewidth=2,
        ax=ax
    )

    ax.set_xlabel('Distance (mm)', fontsize=12)
    ax.set_ylabel('pH', fontsize=12)
    ax.set_ylim([3, 6])

    # Major ticks
    ax.xaxis.set_major_locator(MultipleLocator(1))
    ax.yaxis.set_major_locator(MultipleLocator(1))

    # Minor ticks
    ax.xaxis.set_minor_locator(MultipleLocator(0.1))
    ax.yaxis.set_minor_locator(MultipleLocator(0.25))

    ax.tick_params(axis='both', labelsize=10)

    ax.grid(which='major', alpha=0.5)
    ax.grid(which='minor', alpha=0.15)
    ax.set_axisbelow(True)

    ax.legend(
        title='Experiment',
        fontsize=7,
        loc='lower right',
        ncol=2
    )

    plt.tight_layout()
    plt.savefig(output_folder / 'combined_last_profiles.pdf')
    plt.show()
    plt.close()