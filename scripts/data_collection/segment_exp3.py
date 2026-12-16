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

def get_frames(movie_path, analysis_freq):
    cap = cv2.VideoCapture(str(movie_path))

    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    interval = max(1, round(fps * analysis_freq))

    frames = []

    for frame_idx in range(0, total_frames, interval):
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ret, frame = cap.read()

        if not ret:
            break

        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frames.append(frame_rgb)

    cap.release()
    print(f"Extracted {len(frames)} frames")
    return frames

if __name__ == '__main__':
  #* read in paths 
  base = '/Users/alexandra/Library/CloudStorage/Dropbox/ARO Engineering Consciousness/Data/Device Dynamics/Camera Videos/15s/'
  movie_path = Path(base+'15s.mov')
  output_folder = Path(base + 'Alexandra_Segmentation/')
  viewer_mask_path = output_folder / 'viewer_mask.jpg'
  profile_df_savepath = output_folder / 'ph_profile_data.csv'
  radius_df_savepath = output_folder / 'radius_data.csv'
  profile_plot_path = output_folder / 'ph_profile_plot.png'
  radius_plot_path = output_folder / 'radius_plot.png'
  processed_video_path = output_folder / 'processed_ph_movie.mp4'
  voltage_data_path = output_folder / 'voltage_data.csv'

  #* parameters
  base_yellow = '#A4651D'
  analysis_freq = 5 #grab a image every Xs from movie
  centroid_x, centroid_y = .49, .38
  # Voltage schedule (seconds)
  t01, tN1, v1 = 0, 15, 1.0
  t02, tN2, v2 = 60, 75, 1.0
  t03, tN3, v3 = 120, 135, 1.0
  x_max = 5 #mm
  bounds = [(t01, tN1, v1), (t02, tN2, v2), (t03, tN3, v3)]
  baseline_V = -.5
  gel_width_mm = 10
  ph_change_targets:list = [-.1, -.2, -.5,  -1]
  target_colors = {
    -0.1: 'tab:red',
    -0.2: 'tab:orange',
    -.5: 'tab:green',
    -1: 'tab:blue'
  }
  #* create image stack from movie
  frames = get_frames(movie_path, analysis_freq)
  #* process image stack 
  image_t0, viewer_mask, df_t0 = None, None, pd.DataFrame()
  radius_data, processed_frames = [], []
  for i, frame in enumerate(frames):
          #* process frame 
          print(f'processing {i}/{len(frames)}')
          profile_df_ti, radii_i, image_t0, viewer_mask, processed_frame, gel_width_px, centroid = process_image(
          df_t0, i, frame, base_yellow, (centroid_x, centroid_y),
          image_t0, viewer_mask, viewer_mask_path,
          ph_change_targets, analysis_freq)
          if i == 0:
              df_t0 = profile_df_ti.copy()

          #* draw found circle on processed image 
          pixels_per_mm = gel_width_px / gel_width_mm
          cx, cy = map(int, centroid)
          for target, color in zip(ph_change_targets, target_colors):
              radius_mm = radii_i.get(f'radius_{target}', 0)
              color = tuple(int(c * 255) for c in mcolors.to_rgb(target_colors[target]))
              if pd.notna(radius_mm) and radius_mm > 0:
                  radius_px = int(radius_mm * pixels_per_mm)
                  cv2.circle(processed_frame,(cx, cy),radius_px,color,thickness=1)
          # Find bounding box of viewer mask
          yy, xx = np.where(viewer_mask > 0)

          x_min, x_max = xx.min(), xx.max()
          y_min, y_max = yy.min(), yy.max()

          # Draw rectangle around mask
          cv2.rectangle(
              processed_frame,
              (int(x_min), int(y_min)),
              (int(x_max), int(y_max)),
              (0, 255, 255),  # Cyan (RGB)
              thickness=2
          )
          processed_frames.append(processed_frame)
          #* save data 
          radius_data.append({"i": i, "seconds": i * analysis_freq, **radii_i})
          profile_df_ti.to_csv(profile_df_savepath, mode='w' if i == 0 else 'a', header=(i == 0), index=False)

  #* save processed video
  imageio.mimsave(processed_video_path, processed_frames, fps=10)    
  
  #* save radius df
  radius_df = pd.DataFrame(radius_data)
  radius_df = radius_df.fillna(0)
  radius_df['voltage_V'] = baseline_V

  for t0, t1, V in bounds:
    radius_df.loc[
        radius_df['seconds'].between(t0, t1, inclusive='left'),
        'voltage_V'
    ] = V
  radius_df.to_csv(radius_df_savepath, index=False)
  #* read in processed data
  profile_df_all_time = pd.read_csv(profile_df_savepath)

  #* plot profile over time 
  plot_profile(profile_df_all_time,
      x_col='distance_approx_mm', y_col='delta_ph', time_col='seconds', x_label= 'Distance (mm)', y_label = rf'$\Delta$ pH')
  for target in ph_change_targets:
      plt.axhline(target, color = 'black')
  plt.savefig(str(profile_plot_path))
  plt.close()

  #* save  voltage data 
  ts = np.linspace(0, radius_df['seconds'].max(), 10000)
  vs = np.full_like(ts, baseline_V, dtype=float)

  for t0, t1, V in bounds:
        vs[(ts >= t0) & (ts < t1)] = V
  # Create voltage DataFrame
  voltage_df = pd.DataFrame({'seconds': ts, 'voltage_V': vs})
  voltage_df.to_csv(voltage_data_path, index=False)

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