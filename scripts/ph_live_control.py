import os
import sys
import cv2
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import yaml
from pathlib import Path
import matplotlib.colors as mcolors
import time 

def hex_to_hsv(hex_color):
    rgb = np.array(mcolors.to_rgb(hex_color)) * 255
    rgb = np.uint8([[rgb]])
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)[0, 0]

def create_viewer_mask(image_t0, base_yellow = '#A68B00'):
    hsv = cv2.cvtColor(image_t0, cv2.COLOR_RGB2HSV)
    base_color = hex_to_hsv(base_yellow).astype(int)
    lower_bound = base_color - np.array([10, 100, 100]) #* hue, sat, value lower bound
    upper_bound = base_color + np.array([10, 255, 255]) #* hue, sat, value upper bound
    mask = cv2.inRange(hsv, lower_bound, upper_bound)
    return mask

def alignment(image_t0, image_ti, viewer_mask):
    reference = cv2.cvtColor(image_t0, cv2.COLOR_RGB2GRAY).astype(np.float32) /255.0
    alignment_mask =  np.uint8(viewer_mask == 0) * 255 #* only use outside viewer for alignment
    h, w = reference.shape
    aligned = np.empty_like(reference)
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 50, 1e-6)
    moving = cv2.cvtColor(image_ti, cv2.COLOR_RGB2GRAY).astype(np.float32)/255.0
    warp = np.eye(2, 3, dtype=np.float32)
    try:
        _, warp = cv2.findTransformECC(
            reference, moving,
            warp, cv2.MOTION_TRANSLATION, criteria, alignment_mask
        )

        # Apply estimated translation to original RGB image
        aligned = cv2.warpAffine(
            image_ti, warp, (w, h),
            flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
            borderMode=cv2.BORDER_REFLECT
        )

    except cv2.error:
        print("Alignment failed")
        aligned = image_ti.copy()

    return aligned
def normalize_color(image_t0, image_ti, viewer_mask, sample_size=100):

    # Sample background pixels outside viewer
    background_coords = np.argwhere(viewer_mask == 0)

    rng = np.random.default_rng(42)
    n = min(sample_size, len(background_coords))

    indices = rng.choice(
        len(background_coords),
        size=n,
        replace=False
    )

    coords = background_coords[indices]
    y, x = coords[:, 0], coords[:, 1]

    # Reference RGB values at t0
    reference = image_t0[y, x].astype(np.float32)

    # Current RGB values
    current = image_ti[y, x].astype(np.float32)

    # Calculate background color change
    diff = current - reference
    correction = np.median(diff, axis=0)

    # Correct current image
    normalized = image_ti.astype(np.float32) - correction

    normalized = np.clip(normalized, 0, 255).astype(np.uint8)

    return normalized

def measure_hsv(image_t0, image_ti, i, viewer_mask, 
               x_fraction, y_fraction, 
               threshold, window_size = 10, min_area = 5):
    ys, xs = np.where(viewer_mask > 0)
    x_min, x_max = xs.min(), xs.max()
    y_min, y_max = ys.min(), ys.max()

    # Measurement point
    x = int(x_min + x_fraction * (x_max - x_min))
    y = int(y_max - y_fraction * (y_max - y_min))

    # Local measurement window
    half = window_size // 2

    #* small window around the measurement point to measure hsv
    x1 = max(0, x - half)
    x2 = min(image_ti.shape[1], x1 + window_size)
    y1 = max(0, y - half)
    y2 = min(image_ti.shape[0], y1 + window_size)
    viewer_window = viewer_mask[y1:y2, x1:x2] > 0
    #* measure ph 
    rgb = image_ti[y1:y2, x1:x2][viewer_window].mean(axis=0)
    rgb_uint8 = np.uint8([[rgb]])
    hsv = cv2.cvtColor(rgb_uint8, cv2.COLOR_RGB2HSV)[0, 0]

    #* measure hsv with ph change 
    diff = np.max(np.abs(image_ti.astype(float) - image_t0.astype(float)), axis=2) #* measure rgb difference between pixels
    binary = np.uint8((diff > threshold) & (viewer_mask > 0)) #* find where threshold is fulfilled and inside viewer

    # Identify connected regions
    n, labels, stats, _ = cv2.connectedComponentsWithStats(
        binary,
        connectivity=8
    )
    region_id = labels[y, x] #* which regions contain tip 
    area = 0 #* initialize area to 0
    region_mask = np.zeros_like(binary) #* initialize mask to 0
    if region_id > 0:
        region_area = stats[region_id, cv2.CC_STAT_AREA]
        if region_area >= min_area:
            region_mask = np.uint8(labels == region_id) * 255
            area = region_area
    
    color_data = {
    'i': i,
    'x': x,
    'y': y,
    'hue': hsv[0],
    'sat': hsv[1],
    'val': hsv[2],
    'R': rgb[0],
    'G': rgb[1],
    'B': rgb[2],
    'area_px': area
    }
    #* normalize area by viewer size
    color_data['area_norm'] = color_data['area_px'] / np.count_nonzero(viewer_mask)

    return region_mask, pd.DataFrame([color_data]), (x, y)

def measure_ph_from_rgb(rgb):

    reference_colors = {
        2: "#9D4330",
        3: "#972D0E",
        4: "#913A19",
        5: "#98521C",
        6: "#7A6422",
        7: "#565718",
        8: "#344218",
        9: "#334521",
        10: "#0D1720",
        11: "#1A252F"
    }

    ph_values = np.array(list(reference_colors.keys()), dtype=float)

    ref_rgb = np.array([
        mcolors.to_rgb(color)
        for color in reference_colors.values()
    ])

    rgb = np.asarray(rgb, dtype=float) / 255.0

    distances = []
    interpolated_ph = []

    for i in range(len(ref_rgb) - 1):

        c1 = ref_rgb[i]
        c2 = ref_rgb[i + 1]

        direction = c2 - c1

        fraction = np.dot(rgb - c1, direction) / np.dot(direction, direction)
        fraction = np.clip(fraction, 0, 1)

        projected = c1 + fraction * direction
        distance = np.linalg.norm(rgb - projected)

        ph = ph_values[i] + fraction * (ph_values[i + 1] - ph_values[i])

        distances.append(distance)
        interpolated_ph.append(ph)

    best = np.argmin(distances)

    return interpolated_ph[best]
def plot_segmentation(image_ti, region_mask, centroid, ph, area,
                      save_path=None):

    x, y = centroid

    # Find outline of detected region
    contours, _ = cv2.findContours(
        region_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    # Draw outline on image
    result = image_ti.copy()
    cv2.drawContours(result, contours, -1, (255, 0, 0), 2)

    # Plot image
    fig, ax = plt.subplots(figsize=(10, 7))
    ax.imshow(result)

    # Mark measurement tip
    ax.scatter(x, y, marker='x', color='black', s=10, linewidths=.5)

    ax.set_title(f'pH = {ph:.2f} | Area = {area:.3f}')
    ax.axis('off')

    if save_path is not None:
        fig.savefig(save_path, dpi=150, bbox_inches='tight')

    plt.close(fig)

def plot(ph_df, time_col = 'i'):

    fig, axes = plt.subplots(
        4, 1, figsize=(3, 5),
        sharex=True,
        constrained_layout=True
    )

    sns.lineplot(data=ph_df, x=time_col, y="ph_area", ax=axes[0])
    sns.lineplot(data=ph_df, x=time_col, y="ph_value", ax=axes[1])

    axes[0].set_ylim([-.1, 1.1])
    axes[1].set_ylim([4, 7])
    axes[2].set_ylim([-100, 100])
    axes[3].set_ylim([-1.1, 2.1])

    labels = ["Area (norm)", "pH"]#, "Current (µA)", "Voltage (V)"]

    for ax, label in zip(axes, labels):
        ax.grid(color = 'lightgrey', linewidth = 0.5)
        ax.set_ylabel(label)
    axes[-1].set_xlabel("i")
    return fig, axes
if __name__ == '__main__':
  #* read in paths 
  yaml_path = Path(__file__).resolve().parent.parent / "config.yaml"
  with open(yaml_path, 'r') as f:
      config = yaml.safe_load(f)
  ph_target = config['targets']['ph']
  base_yellow = config['colors']['base_yellow']
  dropbox_folder = config['paths']['dropbox_folder']
  centroid_x = config['exp_params']['centroid_x']
  centroid_y = config['exp_params']['centroid_y']
  imaging_freq = config['imaging_freq']
  output_folder = Path(config['paths']['output_folder'])
  viewer_mask_path = output_folder / 'viewer_mask.tif'
  data_df = pd.DataFrame(columns=['image_path', 'i', 'ph_value', 'ph_area'])
  df_savepath = output_folder / 'ph_data.csv'
  plot_path = output_folder / 'ph_plot.png'

  while True:
    print(f'checking for new images...')
    #* iterate through images in dropbox folder
    for image_path in Path(dropbox_folder).glob('*.jpg'):
        #* find new images in dropbox folder
        if str(image_path) in data_df['image_path'].values:
            continue  # Skip if already processed
        print(f'found new image: {str(image_path).split("/")[-1]}')
        #* assign image index
        if data_df.empty:
            i = 0
            image_t0 = cv2.cvtColor(cv2.imread(str(image_path)), cv2.COLOR_BGR2RGB)
            viewer_mask = create_viewer_mask(image_t0, base_yellow=base_yellow)
            #* save viewer mask produced at t0 for reference
            cv2.imwrite(str(viewer_mask_path), viewer_mask)
            #* create initial entry in dataframe for t0
            data_df.loc[len(data_df)] = {
            'image_path': str(image_path),
            'i': 0,
            'ph_value': np.nan,
            'ph_area': 0
            }
            data_df.to_csv(df_savepath, index=False)
        else:
            i = data_df['i'].max() + 1
            #* align new image to t0
            image_ti = cv2.cvtColor(cv2.imread(str(image_path)), cv2.COLOR_BGR2RGB)
            aligned_image_ti = alignment(image_t0, image_ti, viewer_mask)
            #* normalize color of new image to t0
            norm_image_ti = normalize_color(image_t0, aligned_image_ti, viewer_mask)
            #* measure hsv in center and area of detected region
            mask, color_data_i, centroid = measure_hsv(
                image_t0, norm_image_ti, i, viewer_mask,
                x_fraction=centroid_x, y_fraction=centroid_y,
                threshold=10, window_size=10, min_area=5
            )
            #* convert rgb to ph value
            ph = measure_ph_from_rgb(color_data_i[['R', 'G', 'B']].values[0])
            data_df = pd.concat([data_df, pd.DataFrame([{
                'image_path': str(image_path),
                'i': i,
                'ph_value': ph,
                'ph_area': color_data_i['area_norm'].values[0]
            }])], ignore_index=True)
            data_df.to_csv(df_savepath, index=False)
            #* plot segmentation and save
            segm_path = output_folder / f'segm_{i}.jpg'
            plot_segmentation(image_ti, mask, centroid, ph, color_data_i['area_norm'].iloc[0],
                      save_path=segm_path)
            #* plot ph data and save
            fig, axes = plot(data_df, time_col='i')
            fig.savefig(plot_path, dpi=150, bbox_inches='tight')
            plt.close(fig)

    time.sleep(imaging_freq)