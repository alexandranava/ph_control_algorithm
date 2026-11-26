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

if __name__ == '__main__':
  #* read in paths 
  #exp 7
  base = '/Users/alexandra/Library/CloudStorage/Dropbox/ARO Engineering Consciousness/Data/Device Dynamics/Camera Videos/111826/5 min/'
  current_path = f'{base}CurrentVTime Spores.csv'
  dropbox_folder = '/Users/alexandra/Library/CloudStorage/Dropbox/ARO Engineering Consciousness/Data/Device Dynamics/Camera Videos/111826/5 min/5_min_ON/'
  centroid_x, centroid_y = .53, .33
  
    # exp 6
#   base = '/Users/alexandra/Library/CloudStorage/Dropbox/ARO Engineering Consciousness/Data/Device Dynamics/Camera Videos/111826/2 min/'
#   current_path = '/Users/alexandra/Library/CloudStorage/Dropbox/ARO Engineering Consciousness/Data/Device Dynamics/Camera Videos/111826/2 min/CurrentVTime Spores-22.csv'
#   dropbox_folder = '/Users/alexandra/Library/CloudStorage/Dropbox/ARO Engineering Consciousness/Data/Device Dynamics/Camera Videos/111826/2 min/2_min_ON/'
#   centroid_x, centroid_y = .52, .52


  #* parameters
  base_yellow = '#DF8C3C'
  x_max, gel_width_mm = 5, 10 #mm
  imaging_freq = 60
  ph_change_targets:list = [-1, -0.5, -0.2, -0.1]

     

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


  target_colors = {
    -0.1: 'tab:red', -0.2: 'tab:orange', -.5: 'tab:green', -1: 'tab:blue'}

  reference_colors = {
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
          }


  #* process image stack 
  image_t0, viewer_mask, df_t0 = None, None, pd.DataFrame()
  radius_data, processed_frames = [], []
  processed_images = set()
  i = 0
  video_writer = imageio.get_writer(
      processed_video_path,
      fps=10,
      codec="libx264"
  )
  try:
    while True:
      print(f'checking for new images...')
      #* iterate through images in dropbox folder
      for image_path in sorted(Path(dropbox_folder).glob('*.JPG')):
          #* find new images in dropbox folder
          if str(image_path) in processed_images:
              continue
          
          frame_bgr = cv2.imread(str(image_path))
          frame = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
          frame = resize_frame(frame)
          print(f'found new image: {str(image_path).split("/")[-1]}')
          processed_images.add(str(image_path))
          seconds = i * imaging_freq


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

          #* plot radii over time for each target
          current_df = pd.read_csv(current_path)
          current_df = current_df[current_df['time_s']<= seconds]
          radius_df['time_m'] = radius_df['time_s']/60
          current_df['time_m'] = current_df['time_s']/60
          plot_radius_over_time(radius_df.fillna(0), current_df, time_col = 'time_m', ph_change_targets = ph_change_targets, target_colors = target_colors)
          plt.savefig(radius_plot_path)
          plt.close()

          #* call control algorithm to choose next target
          #next_voltage_length_s = control_algorithm(radius_df, ph_change_target)
          #next_voltage_length_s = 10 

          #* call arduino to set voltage and save data 
          #set_voltage(arduino, 1.0, next_pulse_length * 100)# x100 to convert to ms
          #save_data(data, current_savepath)

          i+= 1

      time.sleep(1)
  finally: 
     video_writer.close() #* press control+c