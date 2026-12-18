import os
import sys
#from cv2.ipp import mask
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import yaml
from pathlib import Path
import cv2 
import tifffile 
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.ticker import MaxNLocator




def align_stack(stack, viewer_mask, scale=0.25):
    """
    Align all frames to frame 0 using translation-only
    registration on the region outside the viewfinder.

    Alignment is estimated at reduced resolution for speed,
    then applied to the original full-resolution frames.

    Parameters
    ----------
    stack : np.ndarray
        RGB image stack (time, height, width, 3).
    viewer_mask : np.ndarray
        Binary mask identifying the viewfinder.
    scale : float
        Resolution scaling factor for alignment.
        Default: 0.5

    Returns
    -------
    aligned : np.ndarray
        Aligned RGB image stack.
    """

    if not 0 < scale <= 1:
        raise ValueError("scale must be between 0 and 1")

    # Reference frame
    reference = cv2.cvtColor(
        stack[0], cv2.COLOR_RGB2GRAY
    ).astype(np.float32) / 255.0

    # Use stationary background for alignment
    alignment_mask = np.uint8(viewer_mask == 0) * 255

    h, w = reference.shape

    # Downsample reference and mask
    small_size = (
        max(1, round(w * scale)),
        max(1, round(h * scale))
    )

    reference_small = cv2.resize(
        reference,
        small_size,
        interpolation=cv2.INTER_AREA
    )

    mask_small = cv2.resize(
        alignment_mask,
        small_size,
        interpolation=cv2.INTER_NEAREST
    )

    # Actual scale after rounding dimensions
    sx = small_size[0] / w
    sy = small_size[1] / h

    aligned = np.empty_like(stack)
    aligned[0] = stack[0]

    criteria = (
        cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT,
        50,
        1e-4
    )

    for t in range(1, len(stack)):

        moving = cv2.cvtColor(
            stack[t], cv2.COLOR_RGB2GRAY
        ).astype(np.float32) / 255.0

        moving_small = cv2.resize(
            moving,
            small_size,
            interpolation=cv2.INTER_AREA
        )

        # Estimate translation at reduced resolution
        warp = np.eye(2, 3, dtype=np.float32)

        try:
            _, warp = cv2.findTransformECC(
                reference_small,
                moving_small,
                warp,
                cv2.MOTION_TRANSLATION,
                criteria,
                mask_small
            )

            # Convert translation to full-resolution pixels
            warp[0, 2] /= sx
            warp[1, 2] /= sy

            # Apply transformation to original RGB frame
            aligned[t] = cv2.warpAffine(
                stack[t],
                warp,
                (w, h),
                flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                borderMode=cv2.BORDER_REFLECT
            )

        except cv2.error:
            print(f"Alignment failed at frame {t}")
            aligned[t] = stack[t]

    return aligned

def view_mask(frame, mask, color=(255, 0, 0), alpha=0.4):
    """
    Overlay a binary segmentation mask on an RGB image.

    Parameters
    ----------
    frame : np.ndarray
        RGB image (height, width, 3).
    mask : np.ndarray
        Binary mask (height, width).
    color : tuple
        RGB overlay color (default: red).
    alpha : float
        Overlay transparency (0 to 1).
    """

    overlay = frame.copy()

    # Convert mask to boolean
    mask = mask > 0

    # Blend mask with original image
    overlay[mask] = (
        (1 - alpha) * frame[mask] +
        alpha * np.array(color)
    ).astype(frame.dtype)

    plt.figure(figsize=(8, 8))
    plt.imshow(overlay)
    plt.axis("off")

def convert_mov_to_tif(movie_path, output_path):

    cap = cv2.VideoCapture(movie_path)

    frames = []

    while True:
        ret, frame = cap.read()

        if not ret:
            break

        # Convert BGR to RGB (preserve colors)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        frames.append(rgb)

    cap.release()

    # Stack frames (time, height, width, channels)
    stack = np.stack(frames)

    # Save RGB TIFF stack
    tifffile.imwrite(
        output_path,
        stack,
        imagej=True,
        photometric="rgb"
    )

    print("Stack shape (t, h, w, c):", stack.shape)
    return stack 


def hex_to_hsv(hex_color):
    rgb = np.array(mcolors.to_rgb(hex_color)) * 255
    rgb = np.uint8([[rgb]])
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)[0, 0]
def fill_mask(mask):
    # Find external contours
    contours, _ = cv2.findContours(
        mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    # Find largest contour
    largest = max(contours, key=cv2.contourArea)

    # Fill contour
    filled_mask = np.zeros_like(mask)

    cv2.drawContours(
        filled_mask,
        [largest],
        -1,
        255,
        thickness=cv2.FILLED
    )

    return filled_mask
def isolate_viewer(
    tif_stack,
    target_yellow="#A68B00",
    hue_tol=15,
    sat_tol=80,
    val_tol=100,
    erosion_size=15
):

    frame0 = tif_stack[0]
    hsv = cv2.cvtColor(frame0, cv2.COLOR_RGB2HSV)

    # Target yellow color
    target = hex_to_hsv(target_yellow).astype(int)

    tolerance = np.array([
        hue_tol, sat_tol, val_tol
    ])

    lower = np.clip(
        target - tolerance,
        [0, 0, 0],
        [179, 255, 255]
    ).astype(np.uint8)

    upper = np.clip(
        target + tolerance,
        [0, 0, 0],
        [179, 255, 255]
    ).astype(np.uint8)

    # Detect yellow region
    mask = cv2.inRange(hsv, lower, upper)

    # Fill largest contour
    filled_mask = fill_mask(mask)

    # Erode to exclude outer border
    kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT,
        (erosion_size, erosion_size)
    )

    inner_mask = cv2.erode(
        filled_mask,
        kernel,
        iterations=1
    )

    return inner_mask

def normalize_color_stack(stack, viewer_mask, sample_size=100):

    stack = stack.astype(np.float32)
    frame0 = stack[0]

    # Coordinates outside viewer
    background_coords = np.argwhere(viewer_mask == 0)

    # Randomly sample background pixels ONCE
    rng = np.random.default_rng(42)

    n = min(sample_size, len(background_coords))

    indices = rng.choice(
        len(background_coords),
        size=n,
        replace=False
    )

    coords = background_coords[indices]
    y, x = coords[:, 0], coords[:, 1]

    # Reference RGB values
    reference = frame0[y, x]

    normalized = np.empty_like(stack, dtype=np.uint8)

    for t, frame in enumerate(stack):

        # Estimate lighting fluctuations from sampled background
        diff = frame[y, x] - reference

        correction = np.median(diff, axis=0)

        # Apply correction to entire frame
        corrected = frame - correction

        normalized[t] = np.clip(
            corrected, 0, 255
        ).astype(np.uint8)

    return normalized
def save_tif(output_path, stack):
        stack = np.stack(stack).astype(np.uint8)
        tifffile.imwrite(
        output_path,
        stack,
        imagej=True,
        photometric="rgb"
    )
def spatial_color_average(stack, viewer_mask, kernel_size=21):

    mask = (viewer_mask > 0).astype(np.float32)

    kernel = (kernel_size, kernel_size)

    # Number/fraction of valid pixels in each window
    weights = cv2.boxFilter(
        mask, -1, kernel, normalize=True
    )

    averaged = np.empty(stack.shape, dtype=np.float32)

    for t, frame in enumerate(stack):

        frame = frame.astype(np.float32)

        # Ignore pixels outside viewer
        masked_frame = frame * mask[:, :, None]

        local_sum = cv2.boxFilter(
            masked_frame,
            -1,
            kernel,
            normalize=True
        )

        averaged[t] = local_sum / np.maximum(
            weights[:, :, None], 1e-8
        )

        averaged[t, mask == 0] = np.nan

    return averaged

def estimate_ph(frame, viewer_mask, reference_colors):

    # Convert image to LAB color space
    lab = cv2.cvtColor(
        frame,
        cv2.COLOR_RGB2LAB
    ).astype(np.float32)

    ph_values = np.array(list(reference_colors.keys()))

    rgb_values = np.array(
        list(reference_colors.values()),
        dtype=np.uint8
    ).reshape(1, -1, 3)

    # Convert reference RGB colors to LAB
    ref_lab = cv2.cvtColor(
        rgb_values,
        cv2.COLOR_RGB2LAB
    )[0].astype(np.float32)

    ph_map = np.full(
        frame.shape[:2],
        np.nan,
        dtype=np.float32
    )

    # Only analyze pixels inside viewer
    pixels = lab[viewer_mask > 0]

    # Color distance to each pH reference
    distances = np.linalg.norm(
        pixels[:, None, :] - ref_lab[None, :, :],
        axis=2
    )

    closest = np.argmin(distances, axis=1)

    ph_map[viewer_mask > 0] = ph_values[closest]

    return ph_map
def convolution(stack, viewer_mask, kernel_size=21):
    """
    Apply spatial averaging convolution inside the viewfinder.
    Preserve original pixels outside the viewfinder.
    """

    mask = (viewer_mask > 0).astype(np.float32)
    kernel = (kernel_size, kernel_size)

    # Number of valid pixels in each neighborhood
    weights = cv2.boxFilter(
        mask,
        -1,
        kernel,
        normalize=True
    )

    convolved_stack = np.empty_like(stack)

    for t, frame in enumerate(stack):

        frame_float = frame.astype(np.float32)

        # Exclude pixels outside the viewfinder
        masked_frame = frame_float * mask[:, :, None]

        # Uniform convolution
        convolved = cv2.boxFilter(
            masked_frame,
            -1,
            kernel,
            normalize=True
        )

        # Correct for edges of the viewfinder
        convolved /= np.maximum(
            weights[:, :, None], 1e-8
        )

        # Keep original image outside the viewfinder
        output = frame.copy()

        output[mask > 0] = np.clip(
            convolved[mask > 0], 0, 255
        ).astype(stack.dtype)

        convolved_stack[t] = output

    return convolved_stack
def measure_dye_region(
    stack,
    viewer_mask,
    x_fraction=0.5,
    y_fraction=1/3,
    threshold=1,
    window_size=21,
    min_area=50
):
    """
    Measure local RGB and hue from a fixed square,
    and dye region area and diameter over time.

    x_fraction: 0 = left, 1 = right
    y_fraction: 0 = bottom, 1 = top
    """

    if not (0 <= x_fraction <= 1 and 0 <= y_fraction <= 1):
        raise ValueError("Fractions must be between 0 and 1")

    if window_size < 1:
        raise ValueError("window_size must be positive")

    # Viewfinder coordinates
    ys, xs = np.where(viewer_mask > 0)

    x_min, x_max = xs.min(), xs.max()
    y_min, y_max = ys.min(), ys.max()

    # Measurement point
    x = int(x_min + x_fraction * (x_max - x_min))
    y = int(y_max - y_fraction * (y_max - y_min))

    # Local measurement window
    half = window_size // 2

    x1 = max(0, x - half)
    x2 = min(stack.shape[2], x1 + window_size)
    y1 = max(0, y - half)
    y2 = min(stack.shape[1], y1 + window_size)

    valid = viewer_mask[y1:y2, x1:x2] > 0

    if not np.any(valid):
        raise ValueError("Measurement window is outside the viewfinder")

    # Reference frame
    reference = stack[0].astype(np.float32)

    masks = np.zeros(stack.shape[:3], dtype=np.uint8)
    measurements = []

    for t, frame in enumerate(stack):

        frame = frame.astype(np.float32)

        # Mean RGB inside fixed measurement window
        rgb = frame[y1:y2, x1:x2][valid].mean(axis=0)

        # Convert mean RGB to hue
        rgb_uint8 = np.uint8([[rgb]])

        hue = float(
            cv2.cvtColor(
                rgb_uint8,
                cv2.COLOR_RGB2HSV
            )[0, 0, 0]
        )

        # Color difference from t0
        diff = np.max(
            np.abs(frame - reference),
            axis=2
        )

        # Threshold inside viewfinder
        binary = np.uint8(
            (diff > threshold) & (viewer_mask > 0)
        )

        # Identify connected regions
        n, labels, stats, _ = cv2.connectedComponentsWithStats(
            binary,
            connectivity=8
        )

        # Region containing measurement point
        region_id = labels[y, x]

        area = 0

        if region_id > 0:
            region_area = stats[region_id, cv2.CC_STAT_AREA]

            if region_area >= min_area:
                region_mask = labels == region_id

                masks[t][region_mask] = 255
                area = region_area

        # Equivalent circle diameter
        diameter = 2 * np.sqrt(area / np.pi)

        measurements.append({
            "t": t,
            "x": x,
            "y": y,
            "hue": hue,
            "R": rgb[0],
            "G": rgb[1],
            "B": rgb[2],
            "area_px": area,
            "diameter_px": diameter
        })

    return masks, pd.DataFrame(measurements), (x, y)


import numpy as np
import matplotlib.pyplot as plt

def plot_color_over_time(ph_df):
    # Extract measured RGB values
    rgb = ph_df[["R", "G", "B"]].to_numpy()
    rgb = np.clip(rgb / 255.0, 0, 1)

    # Create a horizontal color strip
    color_strip = rgb[np.newaxis, :, :]

    fig, ax = plt.subplots(figsize=(8, 1.5))

    ax.imshow(
        color_strip,
        aspect="auto",
        extent=[
            ph_df["time_m"].min(),
            ph_df["time_m"].max(),
            0, 1
        ],
        interpolation="nearest"
    )

    ax.set_xlabel("Time (min)")
    ax.set_yticks([])
    ax.set_title("Measured color over time")

    plt.tight_layout()
    return fig, ax

def save_dye_overlay_movie(
    stack,
    masks,
    centroid,
    output_path,
    fps=30,
    frame_step=1
):
    height, width = stack.shape[1:3]

    writer = cv2.VideoWriter(
        str(output_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height)
    )

    if not writer.isOpened():
        raise RuntimeError("Could not create video")

    try:
        for t in range(0, len(stack), frame_step):

            frame = cv2.cvtColor(
                stack[t].copy(),
                cv2.COLOR_RGB2BGR
            )

            # Find detected region boundary
            contours, _ = cv2.findContours(
                masks[t],
                cv2.RETR_EXTERNAL,
                cv2.CHAIN_APPROX_SIMPLE
            )

            # Draw outline of detected region in black
            cv2.drawContours(
                frame,
                contours,
                -1,
                (0, 0, 0),
                thickness=1
            )

            # Draw red X at measurement point
            cv2.circle(
                frame,
                tuple(map(int, centroid)),
                radius=2,
                color=(0, 0, 0),
                thickness=-1
            )

            writer.write(frame)

    finally:
        writer.release()

    print(f"Saved overlay movie: {output_path}")
def match_color_to_ph(dye_df):

    reference_colors = {
        2: "#EE3E27",
        3: "#ED451D",
        4: "#EA602C",
        5: "#EB7201",
        6: "#CCB803",
        7: "#A2AA0D",
        8: "#6C9532",
        9: "#65933C",
        10: "#12345C",
        11: "#194A7E"
    }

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
    11: "#1A252F",
}

    ph_values = np.array(list(reference_colors.keys()), dtype=float)

    ref_rgb = np.array([
        mcolors.to_rgb(color)
        for color in reference_colors.values()
    ])

    measured_rgb = dye_df[["R", "G", "B"]].to_numpy(dtype=float) / 255

    ph_estimates = []

    for color in measured_rgb:

        if not np.all(np.isfinite(color)):
            ph_estimates.append(np.nan)
            continue

        distances = []
        interpolated_ph = []

        for i in range(len(ref_rgb) - 1):

            c1 = ref_rgb[i]
            c2 = ref_rgb[i + 1]

            direction = c2 - c1

            # Project measured color onto reference segment
            fraction = np.dot(color - c1, direction) / np.dot(direction, direction)

            # Restrict interpolation to segment
            fraction = np.clip(fraction, 0, 1)

            # Closest RGB color on segment
            projected = c1 + fraction * direction

            # Distance from measured color to segment
            distance = np.linalg.norm(color - projected)

            # Interpolated pH
            ph = ph_values[i] + fraction * (
                ph_values[i + 1] - ph_values[i]
            )

            distances.append(distance)
            interpolated_ph.append(ph)

        # Select closest reference segment
        best = np.argmin(distances)

        ph_estimates.append(interpolated_ph[best])

    dye_df = dye_df.copy()
    dye_df["ph"] = ph_estimates

    return dye_df

def plot(potentiostat_data, dye_df, time_col = 'time_m'):

    fig, axes = plt.subplots(
        4, 1, figsize=(3, 5),
        sharex=True,
        constrained_layout=True
    )

    sns.lineplot(data=dye_df, x=time_col, y="area_norm", ax=axes[0])
    sns.lineplot(data=dye_df, x=time_col, y="ph", ax=axes[1])
    sns.lineplot(data=potentiostat_data, x=time_col, y="current_uA", ax=axes[2])
    sns.lineplot(data=potentiostat_data, x=time_col, y="voltage_V", ax=axes[3])

    axes[0].set_ylim([-.1, 1.1])
    axes[1].set_ylim([4, 7])
    axes[2].set_ylim([-100, 100])
    axes[3].set_ylim([-1.1, 2.1])

    labels = ["Area (norm)", "pH", "Current (µA)", "Voltage (V)"]

    for ax, label in zip(axes, labels):
        ax.grid(color = 'lightgrey', linewidth = 0.5)
        ax.set_ylabel(label)
    axes[-1].set_xlabel("t (min)")
    return fig, axes

if __name__ == '__main__':
    yaml_path = Path(__file__).resolve().parent.parent / "config.yaml"

    #* read in paths 
    with open(yaml_path, "r") as f:
        config = yaml.safe_load(f)
    movie_path = Path(config["paths"]["movie_path"])
    tif_path = movie_path.with_suffix(".tif")
    base_dir = Path(config["paths"]["dir"])

    #* define parameters 
    target_yellow = config["colors"]["target_yellow"]
    x_fraction = config["exp_params"]["centroid_x"]
    y_fraction = config["exp_params"]["centroid_y"]

    #* define output paths
    norm_output_path = movie_path.with_name(movie_path.stem + "_norm.tif")
    dye_measurement_path = movie_path.with_name(movie_path.stem + "_overlay.mp4")
    viewfinder_mask_path = movie_path.with_name(movie_path.stem + "_viewfinder_mask.png")
    convoluted_path = movie_path.with_name(movie_path.stem + "_convoluted.tif")
    data_output_path = movie_path.with_name(movie_path.stem + "_data.csv")
    size_fig = movie_path.with_name(movie_path.stem + "_size.png")
    ph_fig = movie_path.with_name(movie_path.stem + "_ph.png")
    #* convert from mov to tif
    stack = convert_mov_to_tif(movie_path, tif_path)

    #* create mask of the viewer 
    viewer_mask = isolate_viewer(stack, target_yellow=target_yellow)
    view_mask(stack[0], viewer_mask, color=(0, 0, 0), alpha=0.4)
    plt.savefig(viewfinder_mask_path, dpi=300, bbox_inches='tight')
    plt.close()

    #* Normalize colors
    stack = normalize_color_stack(stack, viewer_mask)
    save_tif(norm_output_path, stack)

    #* apply convolution to reduce noise 
    convolved_stack = convolution(stack, viewer_mask, kernel_size=35)
    save_tif(convoluted_path, convolved_stack)
    
    #* Measure color around centroid and circle around centroid 
    dye_masks, dye_df, centroid = measure_dye_region(
        convolved_stack,
        viewer_mask,
        x_fraction=x_fraction,
        y_fraction=y_fraction,
        threshold=10,
        window_size=10,
        min_area=5
    )
    dye_df = match_color_to_ph(dye_df)
    dye_df.to_csv(data_output_path, index=False)
    #* Overlay detected region on normalized original frames
    save_dye_overlay_movie(
        stack, dye_masks, centroid,
        output_path=dye_measurement_path, fps=30, frame_step=1
    )

    sns.lineplot(x = 't', y = 'area_px', data = dye_df, label = 'area (px)')
    plt.savefig(size_fig)
    plt.close()
    sns.lineplot(x = 't', y = 'ph', data = dye_df, label = 'ph')
    sns.lineplot(x = 't', y = 'hue', data = dye_df, label = 'hue')
    plt.gca().yaxis.set_major_locator(MaxNLocator(integer=True))

    plt.savefig(ph_fig)


