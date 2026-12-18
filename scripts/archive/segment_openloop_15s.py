import os
import sys
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import yaml
from pathlib import Path
from ph_segmentation import * 
import imageio.v2 as imageio
import matplotlib.colors as mcolors
import cv2


if __name__ == '__main__':
  base = '/Users/alexandra/Library/CloudStorage/Dropbox/ARO Engineering Consciousness/Data/Device Dynamics/openloop_testing/openloop_15s/'
  images_dir = base + 'images/'
  voltage_path = base + 'openloop_15s.csv'

  output_folder = Path(base + 'data/')
  viewer_mask_path = output_folder / 'viewer_mask.jpg'
  profile_df_savepath = output_folder / 'ph_profile_data.csv'
  radius_df_savepath = output_folder / 'radius_data.csv'
  profile_plot_path = output_folder / 'ph_profile_plot.png'
  radius_plot_path = output_folder / 'radius_plot.png'
  processed_video_path = output_folder / 'processed_ph_movie.mp4'

  #* parameters
  base_yellow = "#D08A3C"
  centroid_x, centroid_y = .5, .45
  x_max = 5 #mm
  gel_width_mm = 10
  ph_change_targets:list = [-.1, -.2, -.5,  -1]
  target_colors = {
    -0.1: 'tab:red', -0.2: 'tab:orange', -.5: 'tab:green', -1: 'tab:blue'}

  folder = Path(images_dir)
  image_paths = sorted(folder.glob("*.jpg"))

  #* process image stack 
  image_t0, viewer_mask, df_t0 = None, None, pd.DataFrame()
  radius_data, processed_frames = [], []
  for i, path in enumerate(image_paths):
          frame = read_camera_image(path)
          timestamp = pd.to_datetime(path.stem, format="%Y-%m-%d_%H-%M-%S")
          frame = frame[1000:4504, 2000:6256]
          profile_df_ti, radii_i, image_t0, viewer_mask, processed_frame, gel_width_px, centroid = process_image(
          df_t0, i, frame, path, base_yellow, (centroid_x, centroid_y),
          image_t0, viewer_mask, viewer_mask_path,
          ph_change_targets, timestamp, reference_colors = {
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
          }, time_col = 'time_stamp')
          profile_df_ti['timestamp'] = timestamp
          if i == 0:
              df_t0 = profile_df_ti.copy()

          #* save radius and profile data 
          radius_data.append({"i": i, "timestamp": timestamp, **radii_i})
          profile_df_ti.to_csv(profile_df_savepath, mode='w' if i == 0 else 'a', header=(i == 0), index=False)

          #* draw found circles on processed image 
          pixels_per_mm = gel_width_px / gel_width_mm
          cx, cy = map(int, centroid)
          cv2.drawMarker(
          processed_frame,(cx, cy),color=(0, 0, 0),
          markerType=cv2.MARKER_CROSS, markerSize=8,thickness=3)
          for target in ph_change_targets:
              radius_mm = radii_i.get(f'radius_{target}', 0)
              color = tuple(int(c * 255) for c in mcolors.to_rgb(target_colors[target]))
              if pd.notna(radius_mm) and radius_mm > 0:
                  radius_px = int(radius_mm * pixels_per_mm)
                  cv2.circle(processed_frame,(cx, cy),radius_px,color,thickness=3)
          plt.close()

          #* draw viewfinder box
          yy, xx = np.where(viewer_mask > 0)
          x_min, x_max, y_min, y_max = xx.min(), xx.max(), yy.min(), yy.max()
          cv2.rectangle(processed_frame,(int(x_min), int(y_min)),(int(x_max), int(y_max)),(0, 255, 255), thickness=4)
          processed_frames.append(processed_frame)

  #* save processed video
  imageio.mimsave(processed_video_path, processed_frames, fps=10)    

  #* radius data to df, read voltage and profile data 
  radius_df = pd.DataFrame(radius_data)
  voltage_df = pd.read_csv(voltage_path)
  profile_df_all_time = pd.read_csv(profile_df_savepath)

  #* align data from timestamps
  t0 = pd.to_datetime(voltage_df['timestamp']).min()  
  for df in [voltage_df, radius_df, profile_df_all_time]:
      df["timestamp"] = pd.to_datetime(df["timestamp"])
      df["time_s"] = (df["timestamp"] - t0).dt.total_seconds()
      df["time_m"] = df["time_s"] / 60

  #* save radius and voltage to csv
  radius_df = radius_df.fillna(0)
  radius_df.to_csv(radius_df_savepath, index=False)
  voltage_df.to_csv(voltage_path.replace('.csv', '_processed.csv'), index = False)
  profile_df_all_time.to_csv(profile_df_savepath, index = False)

  # #* plot profile over time 
  # plot_profile(profile_df_all_time,
  #     x_col='distance_approx_mm', y_col='delta_ph', time_col='time_s', x_label= 'Distance (mm)', y_label = rf'$\Delta$ pH')
  # for target in ph_change_targets:
  #     plt.axhline(target, color = 'black')
  # plt.savefig(str(profile_plot_path))
  # plt.close()

  # #* plot radii over time for each target
  # fig, ax = plt.subplots(2, 1, figsize = (6, 3), sharex = True)
  # for target in ph_change_targets:
  #   sns.lineplot(x = 'time_s', y = f'radius_{target}', data = radius_df, color=target_colors[target], ax = ax[0], label = rf'$\Delta$pH = {target}')
  # sns.lineplot(x = 'time_s', y = 'voltage_V', color = 'black', data = voltage_df, ax = ax[1])
  # plt.xlabel('t (sec)')
  # ax[0].set_ylabel('Radius (mm)')
  # ax[1].set_ylabel('Voltage (v)')
  # ax[0].set_ylim([-.1, 4])
  # plt.tight_layout()
  # plt.savefig(radius_plot_path)

