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
from matplotlib.colors import ListedColormap
from matplotlib.ticker import MultipleLocator



def get_frames_timelapse(movie_path, frame_step=1):
    cap = cv2.VideoCapture(str(movie_path))

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frames = []

    for frame_idx in range(0, total_frames, frame_step):
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ret, frame = cap.read()

        if not ret:
            break

        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frames.append(frame_rgb)

    cap.release()
    return frames

def hex_to_hsv(hex_color):
    rgb = np.array(mcolors.to_rgb(hex_color)) * 255
    rgb = np.uint8([[rgb]])
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)[0, 0]
def create_viewer_mask(image_t0, base_yellow='#B77A32'):
    hsv = cv2.cvtColor(image_t0, cv2.COLOR_RGB2HSV)
    base_color = hex_to_hsv(base_yellow).astype(int)

    # lower_bound = base_color - np.array([8, 45, 45]) #* closed loop when less pink 
    # upper_bound = base_color + np.array([8, 45, 45])

    # lower_bound = base_color - np.array([8, 20, 45])# open loop with crop
    # upper_bound = base_color + np.array([8, 20, 45])

    lower_bound = base_color - np.array([8, 45, 45])
    upper_bound = base_color + np.array([8, 45, 45])

    lower_bound = np.clip(lower_bound, [0, 0, 0], [179, 255, 255])
    upper_bound = np.clip(upper_bound, [0, 0, 0], [179, 255, 255])

    mask = cv2.inRange(hsv, lower_bound, upper_bound)

    # Exclude white reflections and dark areas
    saturation = hsv[:, :, 1]
    value = hsv[:, :, 2]

    valid_pixels = (
        (saturation > 45) &
        (value > 55) #&
       # (value < 235)
    )

    mask = mask & (valid_pixels.astype(np.uint8) * 255)

    return mask
def create_viewer_mask_new(image_t0, base_yellow='#B77A32'):
    hsv = cv2.cvtColor(image_t0, cv2.COLOR_RGB2HSV)
    base_color = hex_to_hsv(base_yellow).astype(int)

    lower_bound = base_color - np.array([10, 30, 30]) 
    upper_bound = base_color + np.array([10, 30, 30])

    lower_bound = np.clip(lower_bound, [0, 0, 0], [179, 255, 255])
    upper_bound = np.clip(upper_bound, [0, 0, 0], [179, 255, 255])

    mask = cv2.inRange(hsv, lower_bound, upper_bound)

    # Exclude reflections and dark regions
    saturation = hsv[:, :, 1]
    value = hsv[:, :, 2]

    valid_pixels = (
        (saturation > 45) &
        (value > 55) &
        (value < 235)
    )

    mask = mask & (valid_pixels.astype(np.uint8) * 255)

    # Find connected regions and keep the largest
    n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        mask, connectivity=8
    )

    if n_labels <= 1:
        raise ValueError("No viewfinder detected")

    largest = 1 + np.argmax(
        stats[1:, cv2.CC_STAT_AREA]
    )

    # Get rectangular boundaries
    x = stats[largest, cv2.CC_STAT_LEFT]
    y = stats[largest, cv2.CC_STAT_TOP]
    w = stats[largest, cv2.CC_STAT_WIDTH]
    h = stats[largest, cv2.CC_STAT_HEIGHT]

    # Fill entire rectangle
    viewer_mask = np.zeros_like(mask)
    viewer_mask[y:y+h, x:x+w] = 255

    # print(f"Viewfinder width: {w} px")
    # print(f"Viewfinder height: {h} px")
    # print(f"Viewfinder area: {np.count_nonzero(viewer_mask)} px")

    return viewer_mask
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
def measure_ph_from_rgb(rgb, reference_colors):


    ph_values = np.array(list(reference_colors.keys()), dtype=np.float32)

    ref_rgb = np.array([
        mcolors.to_rgb(color)
        for color in reference_colors.values()
    ], dtype=np.float32)

    # Accept either one RGB pixel or an array of RGB pixels
    rgb = np.asarray(rgb, dtype=np.float32)
    single_pixel = rgb.ndim == 1

    rgb = rgb.reshape(-1, 3) / 255.0

    best_distance = np.full(len(rgb), np.inf, dtype=np.float32)
    best_ph = np.zeros(len(rgb), dtype=np.float32)

    for i in range(len(ref_rgb) - 1):

        c1 = ref_rgb[i]
        c2 = ref_rgb[i + 1]

        direction = c2 - c1

        fraction = np.sum(
            (rgb - c1) * direction, axis=1
        ) / np.dot(direction, direction)

        fraction = np.clip(fraction, 0, 1)

        projected = c1 + fraction[:, None] * direction

        distance = np.sum(
            (rgb - projected)**2, axis=1
        )

        ph = ph_values[i] + fraction * (
            ph_values[i + 1] - ph_values[i]
        )

        update = distance < best_distance

        best_distance[update] = distance[update]
        best_ph[update] = ph[update]

    return best_ph[0] if single_pixel else best_ph


def measure_ph_px(image, centroid: tuple, viewer_mask, mm_max = 4, reference_colors = {
    2: "#9D4330",
    3: "#972D0E",
    4: "#913A19",
    5: "#98521C",
    6: "#7A6422",
    7: "#565718",
    8: "#344218",
    9: "#334521",
    10: "#0D1720",
    11: "#1A252F",
}):

    yy, xx = np.where(viewer_mask > 0)

    if len(xx) == 0:
        raise ValueError("Viewfinder mask is empty")

    x_min, x_max = xx.min(), xx.max()
    y_min, y_max = yy.min(), yy.max()

    xc = x_min + centroid[0] * (x_max - x_min)
    yc = y_min + centroid[1] * (y_max - y_min)

    distances = np.sqrt(
        (xx - xc)**2 + (yy - yc)**2
    )

    gel_width_px = x_max - x_min

    if gel_width_px == 0:
        raise ValueError("Viewfinder width is zero")

    distance_mm = distances * (10 / gel_width_px)

    colors = image[yy, xx]
    ph_values = measure_ph_from_rgb(colors, reference_colors)

    df = pd.DataFrame({
        'x': xx,
        'y': yy,
        'distance_px': distances,
        'distance_mm': distance_mm,
        'ph_value': ph_values
    })
    df = df[df['distance_mm']<= mm_max]

    return df, gel_width_px, (xc, yc)

def measure_ph_profile(df, mm_bin=0.1):

    df['distance_approx_mm'] = (
        df['distance_mm'] / mm_bin
    ).round() * mm_bin

    median_df = (
        df.groupby(['i', 'distance_approx_mm'])['delta_ph']
        .median()
        .reset_index()
    )

    return median_df

def plot_profile(ph_df, time_col='i',
                 x_col='distance_approx_mm',
                 y_col='ph_value',
                 x_label='Distance (mm)',
                 y_label=r'$\Delta$ pH',
                 n_profiles=5):

    # Select 5 evenly spaced timestamps
    times = np.sort(ph_df[time_col].dropna().unique())
    n = min(n_profiles, len(times))

    selected_times = times[
        np.linspace(0, len(times) - 1, n, dtype=int)
    ]

    ph_df = ph_df[ph_df[time_col].isin(selected_times)]

    sns.lineplot(
        x=x_col,
        y=y_col,
        data=ph_df,
        hue=time_col,
        estimator=np.median
    )

    plt.xlabel(x_label)
    plt.ylabel(y_label)


def plot_viewer_mask(image_t0, viewer_mask, centroid):

    # Find viewer mask boundaries
    yy_mask, xx_mask = np.where(viewer_mask > 0)


    x_min, x_max = xx_mask.min(), xx_mask.max()
    y_min, y_max = yy_mask.min(), yy_mask.max()

    # Convert fractional centroid to pixel coordinates
    xc = x_min + centroid[0] * (x_max - x_min)
    yc = y_min + centroid[1] * (y_max - y_min)

    # Plot image and viewer mask
    fig, ax = plt.subplots(figsize=(4, 4))

    ax.imshow(image_t0)

    ax.imshow(
        np.ma.masked_where(viewer_mask == 0, viewer_mask),
        cmap=ListedColormap(['blue']),
        alpha=0.3
    )

    # Mark electrode centroid
    ax.scatter(
        xc, yc,
        color='black',
        s=5,
        zorder=5, marker = 'x'
    )
    ax.axis('off')



    ax.set_xlabel('x (pixels)')
    ax.set_ylabel('y (pixels)')

    plt.tight_layout()


    return fig


def measure_change_ph(df):

    initial_ph = df[df['i'] == 0].set_index(['x', 'y'])['ph_value']

    df['delta_ph'] = df['ph_value'] - initial_ph.reindex(
        pd.MultiIndex.from_frame(df[['x', 'y']])
    ).to_numpy()

    return df

def threshold_ph(df, ph_target, i, time_col='i', measurement_col = 'delta_ph'):

    df_ti = df[df[time_col] == i]

    if ph_target < 0:
        target_met = df_ti[df_ti[measurement_col] <= ph_target]
    else:
        target_met = df_ti[df_ti[measurement_col] >= ph_target]
    area_with_target = target_met['distance_approx_mm'].max()
    return area_with_target
def process_image(df_t0, i, image, image_path, base_yellow, 
                  x1, x2, y1, y2, centroid_x, centroid_y,
                  image_t0, viewer_mask_path,
                  ph_change_target:list, seconds, reference_colors = {
        2: "#8B2018",
        3: "#8D2516",
        4: "#882416",
        5: "#822B16",
        5.5: "#89431D",
        6: "#815B2C",
        6.5: "#5A4415",
        7: "#544B22",
        8: "#383E24",
        9: "#2A3229",
        10: "#1A1D34"
    }, time_col = 'time_s'):


      if i == 0:
          image_t0 = image.copy()

      # Load or create viewer mask
      mask_path = Path(viewer_mask_path).with_suffix('.tif')

      if mask_path.exists() and i!=0:
          viewer_mask = cv2.imread(
              str(mask_path), cv2.IMREAD_GRAYSCALE
          )
      else:
          viewer_mask = create_viewer_mask(
              image_t0, base_yellow=base_yellow
          )

          # Restrict viewer mask to user-selected ROI
          roi_mask = np.zeros_like(viewer_mask)
          roi_mask[y1:y2, x1:x2] = 255

          viewer_mask = cv2.bitwise_and(
              viewer_mask, roi_mask
          )

          cv2.imwrite(str(mask_path), viewer_mask)

      # Convert selected tip to full-image pixel coordinates
      xc = x1 + centroid_x * (x2 - x1)
      yc = y1 + centroid_y * (y2 - y1)

      # Convert to coordinates relative to viewer mask
      yy, xx = np.where(viewer_mask > 0)

      centroid_x = (xc - xx.min()) / (xx.max() - xx.min())
      centroid_y = (yc - yy.min()) / (yy.max() - yy.min())

      if i == 0:
          fig = plot_viewer_mask(
              image_t0, viewer_mask,
              centroid=(centroid_x, centroid_y)
          )

          fig.savefig(viewer_mask_path)
          plt.close(fig)

          norm_image_ti = image_t0.copy()

      else:
          aligned_image_ti = alignment(
              image_t0, image, viewer_mask
          )

          norm_image_ti = normalize_color(
              image_t0, aligned_image_ti, viewer_mask
          )

      df_ti, gel_width_px, centroid_px = measure_ph_px(norm_image_ti,centroid=(centroid_x, centroid_y),viewer_mask=viewer_mask, reference_colors = reference_colors)
      df_ti['image_path'] = image_path
      df_ti['i'] = i
      df_ti[time_col] = seconds

      if i == 0:
        df_ti['delta_ph'] = 0.0
      else:
        baseline_ph = df_t0['ph_value'].to_numpy()

        df_ti['delta_ph'] = (
            df_ti['ph_value'].to_numpy() - baseline_ph
        )
      
      profile_df = measure_ph_profile(df_ti)

      profile_small = (
        profile_df_ti
        .groupby(
            ['i', 'time_s', 'distance_approx_mm'],
            as_index=False
        )[['ph_value', 'delta_ph']]
        .median()
     )

      profile_small.to_csv(
        ph_profile_path,
        mode='a',
        header=not ph_profile_path.exists(),
        index=False
    )
      #* write radius at ti for each delta_ph target. 
      radii_ti = {}
      for target in ph_change_target:
          radius = threshold_ph(profile_df, target, i, measurement_col=f'delta_ph')
          radii_ti[f'radius_{target}'] = radius
      df_ti['time_s'] = seconds
      return (
          df_ti, radii_ti, image_t0, viewer_mask,
          norm_image_ti, gel_width_px, centroid_px
      )

def draw_circle(
    processed_frame,
    centroid,
    gel_width_px,
    gel_width_mm,
    ph_change_targets,
    radii_i,
    target_colors
):
    pixels_per_mm = gel_width_px / gel_width_mm
    cx, cy = map(int, centroid)

    # Draw center marker
    cv2.drawMarker(
        processed_frame,
        (cx, cy),
        color=(0, 0, 0),
        markerType=cv2.MARKER_TILTED_CROSS,
        markerSize=30,
        thickness=2
    )

    for target in ph_change_targets:

        radius_mm = radii_i.get(f'radius_{target}', 0)

        color = tuple(
            int(c * 255)
            for c in mcolors.to_rgb(target_colors[target])
        )



        if pd.notna(radius_mm) and radius_mm > 0:

            radius_px = max(
                1,
                round(radius_mm * pixels_per_mm)
            )


            cv2.circle(
                processed_frame,
                (cx, cy),
                radius_px,
                color,
                thickness=4,
                lineType=cv2.LINE_AA
            )

    return processed_frame


def plot_radius_over_time(radius_df, current_data, time_col = 'time_s', ph_change_targets = None, target_colors = None):
    fig, ax = plt.subplots(3, 1, figsize = (7, 3), sharex = True)
    for target in ph_change_targets:
        sns.lineplot(x = time_col, y = f'radius_{target}', data = radius_df, color=target_colors[target], ax = ax[0], label = rf'$\Delta$pH = {target}')
    sns.lineplot(x = time_col, y = 'current_uA', color = 'black', data = current_data, ax = ax[1])
    sns.lineplot(x = time_col, y = 'voltage_V', color = 'black', data = current_data, ax = ax[2])

    plt.xlabel('t (min)')
    ax[0].set_ylabel('Radius (mm)')
    ax[1].set_ylabel('Current (uA)')
    ax[2].set_ylabel('Voltage (V)')
    ax[2].yaxis.set_major_locator(MultipleLocator(0.5))
    ax[0].set_ylim([-.1, 4])
    for a in ax:
        a.xaxis.set_major_locator(MultipleLocator(1))
        a.grid(axis='x', linestyle='--', alpha=0.4)
    plt.tight_layout()
def read_camera_image(image_path, timeout=3, retry_interval=0.2):

    start = time.monotonic()

    while time.monotonic() - start < timeout:

        frame_bgr = cv2.imread(str(image_path))

        if frame_bgr is not None:
            return cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

        time.sleep(retry_interval)

    return None
def resize_frame(processed_frame):

    # Resize frame for video output
    height, width = processed_frame.shape[:2]

    scale = min(1920 / width, 1080 / height, 1.0)

    new_width = int(width * scale)
    new_height = int(height * scale)

    # Ensure dimensions are even
    new_width -= new_width % 2
    new_height -= new_height % 2

    video_frame = cv2.resize(
        processed_frame,
        (new_width, new_height),
        interpolation=cv2.INTER_AREA
    )
    return video_frame


def rotate_image(frame, angle=-3):
    h, w = frame.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    return cv2.warpAffine(frame, M, (w, h))

if __name__ == '__main__':
  #* read in paths 
  yaml_path = Path(__file__).resolve().parent.parent / "config.yaml"
  with open(yaml_path, 'r') as f:
      config = yaml.safe_load(f)
  ph_change_target = float(config['targets']['ph_change'])
  base_yellow = config['colors']['base_yellow']
  dropbox_folder = config['paths']['dropbox_folder']
  centroid_x = config['exp_params']['centroid_x']
  centroid_y = config['exp_params']['centroid_y']
  imaging_freq = config['imaging_freq']
  output_folder = Path(config['paths']['output_folder'])
  viewer_mask_path = output_folder / 'viewer_mask.jpg'
  data_df = pd.DataFrame(columns=['image_path', 'i', 'x', 'y', 'distance_px', 'ph_value'])
  df_savepath = output_folder / 'ph_data.csv'
  plot_path = output_folder / 'ph_plot.png'


  # image_t0, viewer_mask = None, None
  # while True:
  #   print(f'checking for new images...')
  #   #* iterate through images in dropbox folder
  #   for image_path in sorted(Path(dropbox_folder).glob('*.jpg')):
  #       #* find new images in dropbox folder
  #       if str(image_path) in data_df['image_path'].values:
  #           continue  
  #       print(f'found new image: {str(image_path).split("/")[-1]}')
  #       data_df, radius_i, image_t0, viewer_mask = process_image(
  #           data_df, image_path, base_yellow, centroid_x, centroid_y,
  #           image_t0, viewer_mask, viewer_mask_path,
  #           df_savepath, plot_path, ph_change_target
  #       )
  #       #* feed radius_i into control algorithm I think...


     

  #   time.sleep(imaging_freq)