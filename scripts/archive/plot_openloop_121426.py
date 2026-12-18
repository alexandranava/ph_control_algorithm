import os
import sys
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import yaml
from pathlib import Path
from make_plots import *

if __name__ == "__main__":
  exps = ['openloop_1.5v', 'openloop_15s', 'openloop_10s', 'openloop_2v', 'openloop_20s', 'openloop_30s']
  exps = ['openloop_1.5v']

  for exp in exps:
      base = f'/Users/alexandra/Library/CloudStorage/Dropbox/ARO Engineering Consciousness/Data/Device Dynamics/openloop_testing/{exp}/'
      output_folder = Path(base + 'data/')
      images_dir = base + 'images/'
      voltage_path = base + f'{exp}_processed.csv'
      radius_path = output_folder / 'radius_data.csv'
      ph_profile_path = output_folder/'ph_profile_data.csv'

      
      output_folder = Path(base + 'data/')
      radius_plot_path = output_folder / 'radius_plot.pdf'
      profile_output_path = output_folder/'profiles.pdf'     
      
      #* plot radius over time 
      voltage_df = pd.read_csv(voltage_path)
      radius_df = pd.read_csv(radius_path)
      plot_radius(voltage_df, radius_df, radius_plot_path)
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
