import os
import sys
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import yaml
from pathlib import Path

base = '/Users/alexandra/Desktop/ph_control_algorithm/data/closed_loop_on_imagestack/'
voltage_df_all = pd.DataFrame()
runs = [1, 2, 3, 4]

for run in runs:
    voltage_df = pd.read_csv(base + f'run_{run}/control_data.csv')
    voltage_df['run'] = str(run)
    voltage_df_all = pd.concat([voltage_df_all, voltage_df])

# Load experimental data
voltage_df_true = pd.read_csv(
    '/Users/alexandra/Library/CloudStorage/Dropbox/ARO Engineering Consciousness/Data/ClosedLoop_Test/121526/Test10/Output/control_data.csv'
)

voltage_df_true['run'] = 'True'

voltage_df_all = pd.concat(
    [voltage_df_true, voltage_df_all],
    ignore_index=True
)

sns.lineplot(
    x='i',
    y='pulse_length_s',
    data=voltage_df_all,
    hue='run',
    drawstyle='steps-post'
)

print(voltage_df_all['run'].unique())
plt.show()

