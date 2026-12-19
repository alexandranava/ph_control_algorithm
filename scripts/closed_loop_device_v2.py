from ph_segmentation_v2 import *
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
#from closed_loop_device import * 
from select_roi import * 

def print_timing(label, start):
    now = time.perf_counter()
    print(f"[TIMING] {label}: {now - start:.3f} s")
    return now



if __name__ == '__main__':
  #* read in paths 
  TEST_NUMBER = 17
  DAY = 121826
  base = rf'/Users/alexandra/Library/CloudStorage/Dropbox/ARO Engineering Consciousness/Data/ClosedLoop_Test/{DAY}/Test{TEST_NUMBER}/'
  camera_folder = rf'/Users/alexandra/Library/CloudStorage/Dropbox/ARO Engineering Consciousness/Data/ClosedLoop_Test/{DAY}/Test{TEST_NUMBER}/camera_images/'
  
  #* parameters
  imaging_freq = 60
  ph_change_targets:list = [-.2]
  target_radius = 1
  voltage_on, voltage_off = 1, -.5
  processing_time = 35
  gel_width_mm, r_max = 10, 5
  initial_pulse_length = .5

  

  #* output files
  output_folder = Path(base + 'Output/')
  output_folder.mkdir(parents=True, exist_ok=True)
  viewer_mask_path = output_folder / 'viewer_mask.jpg'
  profile_df_savepath = output_folder / 'ph_profile_data.csv'
  radius_df_savepath = output_folder / 'radius_data.csv'
  profile_plot_path = output_folder / 'ph_profile_plot.png'
  radius_plot_path = output_folder / 'radius_plot.png'
  processed_video_path = output_folder / 'processed_ph_movie.mp4'
  voltage_data_path = output_folder / 'voltage_data.csv'
  control_data_path = output_folder / 'control_data.csv'

  #* initialize controller
  tau_max = min(imaging_freq - processing_time, .75*imaging_freq)
  controller = initialize_smc(
      kappa1=0.1,
      kappa2=0.0001,
      rho1=0.005,
      rho2=0.005, #* try to 0.02 next 
      max_pulse=tau_max,
      target=target_radius, initial_pulse = initial_pulse_length)
  
  #* pick target colors
  target_colors = {
    -0.1: 'tab:red', -0.2: 'tab:orange', -0.5: 'tab:green', -1: 'tab:blue'}
  reference_colors = {
          2: "#E83B16", 3: "#ED4510", 4: "#F15A0A", 5: "#F49A12",
          6: "#C5BC17", 7: "#91A52A", 8: "#4D8730", 9: "#477A39",
          10: "#17445B", 11: "#23516B"}


  #* process image stack 
  image_t0, viewer_mask, df_t0 = None, None, pd.DataFrame()
  radius_data, processed_frames, = [], []
  processed_images = set()


  #* video intialization
  video_writer = imageio.get_writer(processed_video_path, fps=10,
      codec="libx264"
  )

  #* arduino initialization
  arduino = connect_arduino("/dev/cu.usbmodem11401")
  data, last_time = [], None

  #* voltage data initialization 
  pd.DataFrame(
      columns=["time_s", 'timestamp', "voltage_V", "current_uA"]
  ).to_csv(voltage_data_path, index=False)
  control_data = []



  start_time = time.monotonic() 
  previous_time = None
  i = 0

  try:
    send_command(arduino, f"REST,{voltage_off}")
    while True:
      print(f'checking for new images...')
      
      #* iterate through images in dropbox folder
      for image_path in sorted(Path(camera_folder).glob('*.jpg')):
          # find new images in dropbox folder
          if str(image_path) in processed_images: 
              continue
          
          # processing timer initializations
          iteration_start = time.perf_counter()
          t = iteration_start

          # read image and get timestamp from image name 
          frame = read_camera_image(image_path)
          if frame is None: 
             continue
          
          frame = cv2.resize( #**********************************************
          frame, None,
          fx=0.25, fy=0.25,
          interpolation=cv2.INTER_AREA
          )
          t = print_timing("Image reading", t)
          timestamp = pd.to_datetime(image_path.stem, format="%Y-%m-%d_%H-%M-%S")
          print(f"found new image: {image_path.name} with shape {frame.shape}")
          processed_images.add(str(image_path))


          # open if first image and select x_left, x_right, y_left, y_right, x_tip, y_tip
          if i == 0:
             x1, x2, y1, y2, centroid_x, centroid_y = select_roi_and_tip(frame)
             roi = frame[y1:y2, x1:x2]

             median_rgb = np.median(roi.reshape(-1, 3), axis=0)
             base_yellow = mcolors.to_hex(median_rgb / 255)

             print(f"Detected agar color: {base_yellow}")
          #* time since python algorithm started: 
          seconds = time.monotonic() - start_time

          #* preprocessing, profile collection, and radius with threshold collection. 
          baseline_df, radii_i, image_t0, viewer_mask, \
          processed_frame, gel_width_px, centroid_px, \
          profile_df = process_image(#**********************************************
          df_t0, i, frame, image_path, base_yellow,
          x1, x2, y1, y2, centroid_x, centroid_y,
          image_t0, viewer_mask_path,
          ph_change_targets, seconds,
          reference_colors=reference_colors)


          profile_df['timestamp'] = timestamp
          if i == 0:
              df_t0 = baseline_df.copy()
          t = print_timing("Image segmentation", t)
          

          #* save radius and profile data 
          radius_data.append({"i": i, 'timestamp': timestamp, "time_s": seconds, **radii_i})
          profile_df.to_csv(profile_df_savepath, mode='w' if i == 0 else 'a', header=(i == 0), index=False)
          radius_df = pd.DataFrame(radius_data)
          radius_df.to_csv(radius_df_savepath, index=False)
          t = print_timing("CSV saving", t)

          #* video saving
          # draw found region
          processed_frame = draw_circle(processed_frame, centroid_px, gel_width_px, gel_width_mm, ph_change_targets, radii_i, target_colors)
          plt.close()
          # draw viewfinder box
          yy, xx = np.where(viewer_mask > 0)
          x_min, x_max, y_min, y_max = xx.min(), xx.max(), yy.min(), yy.max()
          cv2.rectangle(processed_frame,(int(x_min), int(y_min)),(int(x_max), int(y_max)),(0, 255, 255), thickness=2)
          video_frame = resize_frame(processed_frame)
          video_writer.append_data(video_frame)
          t = print_timing("Video processing", t)

          #* call control algorithm to choose next target
          measured_radius = radii_i[f'radius_{ph_change_targets[0]}']
          if not np.isfinite(measured_radius):
             measured_radius = 0.0
          dt = imaging_freq if previous_time is None else seconds - previous_time
          next_voltage_length_s = controller(measured_radius, dt=dt)
          previous_time = seconds
          next_voltage_length_s = np.clip(next_voltage_length_s, 0, tau_max)
        #   if i == 0:
        #      next_voltage_length_s = 0.0
        #   if measured_radius >= target_radius: #****** ADDED 12/18 AS TEST
        #      next_voltage_length_s = 0.0
          print(f'Measured radius: {measured_radius:.3f} mm')
          print(f'Next pulse: {next_voltage_length_s:.3f} s')
          
          #* save control data 
          control_data.append({"i": i,"time_s": seconds,
              "measured_radius": measured_radius,"target_radius": target_radius,
              "error": target_radius - measured_radius, "pulse_length_s": next_voltage_length_s, "voltage_V": voltage_on, 'timestamp': timestamp
          })
          pd.DataFrame(control_data).to_csv(control_data_path, index=False)

          #* call arduino to set voltage and save data
          print_timing("TOTAL PROCESSING TIME", iteration_start)
          t = time.perf_counter()
          if next_voltage_length_s > 0:
              set_voltage(
                  arduino,
                  voltage_on,
                  int(next_voltage_length_s * 1000))

              last_time = record_data(
                  arduino, data, last_time,
                  duration_s=next_voltage_length_s + 0.5
              )

              save_data(data, voltage_data_path)

          print_timing("Voltage application and recording", t)
          print_timing("TOTAL ITERATION TIME", iteration_start)

          i += 1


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


