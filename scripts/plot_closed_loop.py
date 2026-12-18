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
  base = '/Users/alexandra/Library/CloudStorage/Dropbox/ARO Engineering Consciousness/Data/ClosedLoop_Test/'
  exps = ['121826/Test12/', '121826/Test13/']

  for exp in exps:
      #* input paths
      output_folder = Path(base + exp + 'Output/')
      voltage_path = output_folder / 'voltage_data.csv'
      radius_path = output_folder / 'radius_data.csv'
      ph_profile_path = output_folder/'ph_profile_data.csv'

      #* output paths
      radius_plot_path = output_folder / 'radius_plot.pdf'
      profile_output_path = output_folder/'profiles.pdf'     
      
      #* read data 
      voltage_df = pd.read_csv(voltage_path)
      radius_df = pd.read_csv(radius_path)
      profile_df = pd.read_csv(
        ph_profile_path,
        usecols=['distance_approx_mm', 'ph_value', 'timestamp']
      )


      #* process data 
      
      #* process and save voltage data 
      voltage_df = pd.read_csv(voltage_path)
      t0 = pd.to_datetime(voltage_df['timestamp']).min()  
      for i,df in enumerate([voltage_df, radius_df, profile_df]):
          print(f'processing ')
          df["timestamp"] = pd.to_datetime(df["timestamp"])
          df["time_s"] = (df["timestamp"] - t0).dt.total_seconds()
          df["time_m"] = df["time_s"] / 60
      radius_df = radius_df.fillna(0)

      #* plot radius over time 
      plot_radius(voltage_df, radius_df, radius_plot_path, ph_change_targets=[-.5])
      plt.close()
      
      #* plot profile at the top of each minute
      print(f'Plotting {len(profile_df):,} rows', flush=True)
      plt.figure(figsize=(4, 2.5))
      plot_profile(profile_df)
      plt.savefig(profile_output_path)
      plt.close()

      print(f'Finished {exp}', flush=True)
