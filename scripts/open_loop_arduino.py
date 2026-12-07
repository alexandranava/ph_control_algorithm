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
import time 
from matplotlib.ticker import MultipleLocator
from set_voltage import * 
from smc_controller import *

# def plot_radius_over_time(radius_df, current_data, time_col = 'time_s', ph_change_targets = None, target_colors = None):
#     fig, ax = plt.subplots(3, 1, figsize = (6, 3), sharex = True)
#     for target in ph_change_targets:
#         sns.lineplot(x = time_col, y = f'radius_{target}', data = radius_df, color=target_colors[target], ax = ax[0], label = rf'$\Delta$pH = {target}')
#     sns.lineplot(x = time_col, y = 'current_uA', color = 'black', data = current_data, ax = ax[1])
#     sns.lineplot(x = time_col, y = 'voltage_V', color = 'black', data = current_data, ax = ax[2])
#     plt.xlabel('t (min)')
#     ax[0].set_ylabel('Radius (mm)')
#     ax[1].set_ylabel('Current (uA)')
#     ax[2].set_ylabel('Voltage (V)')
#     ax[2].yaxis.set_major_locator(MultipleLocator(0.5))
#     ax[0].set_ylim([-.1, 4])
#     plt.tight_layout()


if __name__ == '__main__':
  #* read in paths 

  base = '/Users/alexandra/Library/CloudStorage/Dropbox/ARO Engineering Consciousness/Data/Device Dynamics/Camera Videos/111826/2 min/'
  camera_folder = '/Users/alexandra/Library/CloudStorage/Dropbox/ARO Engineering Consciousness/Data/Device Dynamics/Camera Videos/111826/2 min/2_min_ON/'
  centroid_x, centroid_y = .52, .52

  

  #* parameters
  base_yellow = '#DF8C3C'
  x_max, gel_width_mm = 5, 10 #mm
  imaging_freq = 10
  ph_change_targets:list = [-1]
  target_radius = 1
  voltage_on = 2
  max_pulse = 7
     

  #* output files
  output_folder = Path(base + 'Segmentation/')
  output_folder.mkdir(parents=True, exist_ok=True)
  viewer_mask_path = output_folder / 'viewer_mask.jpg'
  profile_df_savepath = output_folder / 'ph_profile_data.csv'
  radius_df_savepath = output_folder / 'radius_data.csv'
  profile_plot_path = output_folder / 'ph_profile_plot.png'
  radius_plot_path = output_folder / 'radius_plot.png'
  processed_video_path = output_folder / 'processed_ph_movie.mp4'
  voltage_data_path = output_folder / 'voltage_data.csv'
  control_data_path = output_folder / 'control_data.csv'
  print(f'outputting to {output_folder}')

  #* initialize controller
  # controller = initialize_smc(
  #     K=0.005, rho=0.005, max_pulse=max_pulse, target=target_radius)
  controller = initialize_smc(
      kappa1=0.005,
      kappa2=0.005,
      rho1=0.005,
      rho2=0.005,
      max_pulse=max_pulse,
      target=target_radius)
  target_colors = {
    -0.1: 'tab:red', -0.2: 'tab:orange', -.5: 'tab:green', -1: 'tab:blue'}
  reference_colors = {
          2: "#E83B16", 3: "#ED4510", 4: "#F15A0A", 5: "#F49A12",
          6: "#C5BC17", 7: "#91A52A", 8: "#4D8730", 9: "#477A39",
          10: "#17445B", 11: "#23516B"}


  #* process image stack 
  image_t0, viewer_mask, df_t0 = None, None, pd.DataFrame()
  radius_data, processed_frames, = [], []
  processed_images = set()
  i = 0
  video_writer = imageio.get_writer(
      processed_video_path,
      fps=10,
      codec="libx264"
  )
  arduino = connect_arduino("/dev/cu.usbmodem1401")
  data, last_time = [], None

  pd.DataFrame(
      columns=["time_s", "voltage_V", "current_uA"]
  ).to_csv(voltage_data_path, index=False)
  control_data = []
  start_time = time.monotonic() 
  try:
    while True:
      print(f'checking for new images...')
      #* iterate through images in dropbox folder
      for image_path in sorted(Path(camera_folder).glob('*.JPG')):
          #* find new images in dropbox folder
          if str(image_path) in processed_images:
              continue
          
          frame_bgr = cv2.imread(str(image_path))
          frame = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
          frame = resize_frame(frame)
          print(f'found new image: {str(image_path).split("/")[-1]}')
          processed_images.add(str(image_path))
          seconds = time.monotonic() - start_time


          profile_df_ti, radii_i, image_t0, viewer_mask, processed_frame, gel_width_px, centroid = process_image(
          df_t0, i, frame, image_path, base_yellow, (centroid_x, centroid_y),
          image_t0, viewer_mask, viewer_mask_path,
          ph_change_targets, imaging_freq, reference_colors=reference_colors)

          if i == 0:
              df_t0 = profile_df_ti.copy()

          #* save radius and profile data 
          radius_data.append({"i": i, "time_s": seconds, **radii_i})
          profile_df_ti.to_csv(profile_df_savepath, mode='w' if i == 0 else 'a', header=(i == 0), index=False)
          radius_df = pd.DataFrame(radius_data)
          radius_df.to_csv(radius_df_savepath, index=False)

          #* video saving
          # draw found region
          processed_frame = draw_circle(processed_frame, centroid, gel_width_px, gel_width_mm, ph_change_targets, radii_i, target_colors)
          plt.close()
          # draw viewfinder box
          yy, xx = np.where(viewer_mask > 0)
          x_min, x_max, y_min, y_max = xx.min(), xx.max(), yy.min(), yy.max()
          cv2.rectangle(processed_frame,(int(x_min), int(y_min)),(int(x_max), int(y_max)),(0, 255, 255), thickness=2)
          video_frame = resize_frame(processed_frame)
          video_writer.append_data(video_frame)


          #* plot profile over time 
          profile_df_all_time = pd.read_csv(profile_df_savepath)
          plot_profile(profile_df_all_time,
              x_col='distance_approx_mm', y_col='delta_ph', time_col='time_s', x_label= 'Distance (mm)', y_label = rf'$\Delta$ pH', n_profiles = i)
          for target in ph_change_targets:
              plt.axhline(target, color = 'black')
          plt.savefig(str(profile_plot_path))
          plt.close()


          #* call control algorithm to choose next target
          measured_radius = radii_i[f'radius_{ph_change_targets[0]}']
          if not np.isfinite(measured_radius):
             measured_radius = 0.0

          next_voltage_length_s = controller(
              measured_radius,
              dt=imaging_freq
          )

          next_voltage_length_s = np.clip(
              next_voltage_length_s, 0, max_pulse
          )
          #* set remaining voltage to -0.5
          




          print(f'Measured radius: {measured_radius:.3f} mm')
          print(f'Next pulse: {next_voltage_length_s:.3f} s')
          
          control_data.append({
              "i": i,
              "time_s": seconds,
              "measured_radius": measured_radius,
              "target_radius": target_radius,
              "error": target_radius - measured_radius,
              "pulse_length_s": next_voltage_length_s,
              "voltage_V": voltage_on
          })

          pd.DataFrame(control_data).to_csv(
              control_data_path, index=False
          )
          #* call arduino to set voltage and save data
          if next_voltage_length_s > 0:
              set_voltage(
                  arduino,
                  voltage_on,
                  int(next_voltage_length_s * 1000)
              )

              last_time = record_data(
                  arduino, data, last_time,
                  duration_s=next_voltage_length_s + 0.5
              )

              save_data(data, voltage_data_path)
          
          i += 1

          #* plot radii over time for each target
          current_df = pd.read_csv(voltage_data_path)
          radius_df['time_m'] = radius_df['time_s']/60
          current_df['time_m'] = (
              current_df['time_s'] - current_df['time_s'].iloc[0]
          ) / 60
          plot_radius_over_time(radius_df.fillna(0), current_df, time_col = 'time_m', ph_change_targets = ph_change_targets, target_colors = target_colors)
          plt.savefig(radius_plot_path)
          plt.close()
      #* record data while waiting for new images
      last_time = record_data(
          arduino, data, last_time, duration_s=0.1
      )
      save_data(data, voltage_data_path)
  finally:
      try:
          send_command(arduino, "STOP")

          last_time = record_data(
              arduino, data, last_time, duration_s=2.5
          )
      finally:
          save_data(data, voltage_data_path)
          arduino.close()
          video_writer.close()