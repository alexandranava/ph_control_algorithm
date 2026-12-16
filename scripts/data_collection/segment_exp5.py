from ph_segmentation import *
import cv2
import imageio.v2 as imageio
import os
import sys
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import yaml
from pathlib import Path
import matplotlib.colors as mcolors
from parse_pssession import extract_data

if __name__ == '__main__':
  #* read in paths 
  base = '/Users/alexandra/Library/CloudStorage/Dropbox/ARO Engineering Consciousness/Data/Device Dynamics/1V-1V/'
  movie_path = Path(base+'1v-1v.MOV')
  potentiostat_data = '/Users/alexandra/Library/CloudStorage/Dropbox/ARO Engineering Consciousness/Data/Device Dynamics/Raw voltage data/CurrentVTime_1V_1V.pssession'


  output_folder = Path(base + 'Alexandra_Segmentation/')
  viewer_mask_path = output_folder / 'viewer_mask.jpg'
  profile_df_savepath = output_folder / 'ph_profile_data.csv'
  radius_df_savepath = output_folder / 'radius_data.csv'
  profile_plot_path = output_folder / 'ph_profile_plot.png'
  radius_plot_path = output_folder / 'radius_plot.png'
  processed_video_path = output_folder / 'processed_ph_movie.mp4'
  voltage_data_path = output_folder / 'voltage_data.csv'

  #* parameters
  base_yellow = '#8F7713'
  centroid_x, centroid_y = .5, .7
  x_max = 5 #mm
  gel_width_mm = 10
  ph_change_targets:list = [-.1, -.2, -.5,  -1]
  target_colors = {
    -0.1: 'tab:red',
    -0.2: 'tab:orange',
    -.5: 'tab:green',
    -1: 'tab:blue'
  }
  voltage_df = extract_data(potentiostat_data)
  exp_duration_s = voltage_df['seconds'].max()

  #* create image stack from movie and approximate seconds elapsed for each frame
  frames = get_frames_timelapse(movie_path, frame_step = 1)
  frame_times = np.linspace(0,exp_duration_s,len(frames))
  analysis_freq = (np.mean(np.diff(frame_times))if len(frame_times) > 1 else 0)

  #* process image stack 
  image_t0, viewer_mask, df_t0 = None, None, pd.DataFrame()
  radius_data, processed_frames = [], []
  for i, (frame, seconds) in enumerate(zip(frames, frame_times)):
          print(f'processing {i}/{len(frames)}')
          profile_df_ti, radii_i, image_t0, viewer_mask, processed_frame, gel_width_px, centroid = process_image(
          df_t0, i, frame, base_yellow, (centroid_x, centroid_y),
          image_t0, viewer_mask, viewer_mask_path,
          ph_change_targets, analysis_freq, reference_colors = {
          2: "#E83B16",
          3: "#ED4510",
          4: "#F15A0A",
          5: "#F49A12",
          6: "#C5BC17",
          7: "#91A52A",
          8: "#4D8730",
          9: "#477A39",
          10: "#17445B",
          11: "#23516B"
          })
          profile_df_ti['seconds'] = seconds
          if i == 0:
              df_t0 = profile_df_ti.copy()

          #* save radius and profile data 
          radius_data.append({"i": i, "seconds": seconds, **radii_i})
          profile_df_ti.to_csv(profile_df_savepath, mode='w' if i == 0 else 'a', header=(i == 0), index=False)

          #* draw found circles on processed image 
          pixels_per_mm = gel_width_px / gel_width_mm
          cx, cy = map(int, centroid)
          cv2.drawMarker(
          processed_frame,(cx, cy),color=(0, 0, 0),
          markerType=cv2.MARKER_CROSS, markerSize=8,thickness=1)
          for target in ph_change_targets:
              radius_mm = radii_i.get(f'radius_{target}', 0)
              color = tuple(int(c * 255) for c in mcolors.to_rgb(target_colors[target]))
              if pd.notna(radius_mm) and radius_mm > 0:
                  radius_px = int(radius_mm * pixels_per_mm)
                  cv2.circle(processed_frame,(cx, cy),radius_px,color,thickness=1)
          plt.close()

          #* draw viewfinder box
          yy, xx = np.where(viewer_mask > 0)
          x_min, x_max, y_min, y_max = xx.min(), xx.max(), yy.min(), yy.max()
          cv2.rectangle(processed_frame,(int(x_min), int(y_min)),(int(x_max), int(y_max)),(0, 255, 255), thickness=2)
          processed_frames.append(processed_frame)

  #* save processed video
  imageio.mimsave(processed_video_path, processed_frames, fps=10)    
  
  #* save radius df
  voltage_df = voltage_df.sort_values('seconds')
  radius_df = pd.DataFrame(radius_data)
  radius_df = radius_df.fillna(0)
  radius_df['voltage_V'] = np.interp(radius_df['seconds'],voltage_df['seconds'],voltage_df['voltage_V'])
  radius_df.to_csv(radius_df_savepath, index=False)
  voltage_df.to_csv(voltage_data_path, index=False)

  #* plot profile over time 
  profile_df_all_time = pd.read_csv(profile_df_savepath)
  plot_profile(profile_df_all_time,
      x_col='distance_approx_mm', y_col='delta_ph', time_col='seconds', x_label= 'Distance (mm)', y_label = rf'$\Delta$ pH')
  for target in ph_change_targets:
      plt.axhline(target, color = 'black')
  plt.savefig(str(profile_plot_path))
  plt.close()

  #* plot radii over time for each target
  fig, ax = plt.subplots(2, 1, figsize = (6, 3), sharex = True)
  for target in ph_change_targets:
    sns.lineplot(x = 'seconds', y = f'radius_{target}', data = radius_df, color=target_colors[target], ax = ax[0], label = rf'$\Delta$pH = {target}')
  sns.lineplot(x = 'seconds', y = 'voltage_V', color = 'black', data = voltage_df, ax = ax[1])
  plt.xlabel('t (sec)')
  ax[0].set_ylabel('Radius (mm)')
  ax[1].set_ylabel('Voltage (v)')
  ax[0].set_ylim([-.1, 4])
  plt.tight_layout()
  plt.savefig(radius_plot_path)