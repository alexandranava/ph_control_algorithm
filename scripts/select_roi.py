import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np


def select_roi_and_tip(image):

    h, w = image.shape[:2]

    fig, ax = plt.subplots(figsize=(10, 8))
    display_image = image[::4, ::4]

    ax.imshow(
        display_image,
        extent=(0, w, h, 0),
        interpolation='nearest'
    )
    ax.axis('off')
    ax.set_title('press "enter" to confirm')
    

    # Initial positions
    roi = np.array([
        w * 0.25, w * 0.75,
        h * 0.25, h * 0.75
    ])

    tip = np.array([w / 2, h / 2])

    drag = None
    last_pos = None
    result = None

    # ROI rectangle
    rect = Rectangle(
        (roi[0], roi[2]),
        roi[1] - roi[0],
        roi[3] - roi[2],
        facecolor=(0.2, 0.2, 0.2, 0.25),
        edgecolor='black',
        linewidth=1
    )

    ax.add_patch(rect)

    # Corner handles
    corners, = ax.plot(
        [], [], 'ks',
        markersize=3,
        zorder=5
    )

    # Electrode tip
    tip_marker, = ax.plot(
        [tip[0]], [tip[1]],
        'kx',
        markersize=8,
        markeredgewidth=1.5,
        zorder=10
    )

    def corner_positions():
        x1, x2, y1, y2 = roi

        return np.array([
            [x1, y1],
            [x2, y1],
            [x1, y2],
            [x2, y2]
        ])

    def update():
        x1, x2, y1, y2 = roi

        rect.set_xy((x1, y1))
        rect.set_width(x2 - x1)
        rect.set_height(y2 - y1)

        c = corner_positions()
        corners.set_data(c[:, 0], c[:, 1])

        tip_marker.set_data([tip[0]], [tip[1]])

        fig.canvas.draw_idle()

    def on_press(event):
        nonlocal drag, last_pos

        if event.inaxes != ax or event.button != 1:
            return

        pos = np.array([event.xdata, event.ydata])
        last_pos = pos

        # Compare distances in screen pixels
        mouse = np.array([event.x, event.y])

        tip_screen = ax.transData.transform(tip)

        # Check whether clicking the tip
        if np.linalg.norm(mouse - tip_screen) < 20:
            drag = 'tip'
            return

        # Check whether clicking a corner
        corner_screen = ax.transData.transform(
            corner_positions()
        )

        distances = np.linalg.norm(
            corner_screen - mouse, axis=1
        )

        if distances.min() < 15:
            drag = int(distances.argmin())
            return

        # Check whether clicking inside ROI
        x1, x2, y1, y2 = roi

        if x1 <= pos[0] <= x2 and y1 <= pos[1] <= y2:
            drag = 'roi'

    def on_motion(event):
        nonlocal last_pos

        if drag is None or event.inaxes != ax:
            return

        pos = np.array([event.xdata, event.ydata])
        dx, dy = pos - last_pos

        if drag == 'tip':
            tip[:] = pos

        elif drag == 'roi':
            dx = np.clip(dx, -roi[0], w - roi[1])
            dy = np.clip(dy, -roi[2], h - roi[3])

            roi[:] += [dx, dx, dy, dy]

        else:
            x_idx = [0, 1, 0, 1][drag]
            y_idx = [2, 2, 3, 3][drag]

            if x_idx == 0:
                roi[0] = np.clip(pos[0], 0, roi[1] - 10)
            else:
                roi[1] = np.clip(pos[0], roi[0] + 10, w)

            if y_idx == 2:
                roi[2] = np.clip(pos[1], 0, roi[3] - 10)
            else:
                roi[3] = np.clip(pos[1], roi[2] + 10, h)

        last_pos = pos
        update()

    def on_release(event):
        nonlocal drag
        drag = None

    def on_key(event):
        nonlocal result

        if event.key != 'enter':
            return

        x1 = int(np.floor(roi[0]))
        x2 = int(np.ceil(roi[1]))
        y1 = int(np.floor(roi[2]))
        y2 = int(np.ceil(roi[3]))

        if not (x1 <= tip[0] < x2 and y1 <= tip[1] < y2):
            print("Tip must be inside ROI.")
            return

        centroid_x = (tip[0] - x1) / (x2 - x1)
        centroid_y = (tip[1] - y1) / (y2 - y1)

        result = (
            x1, x2, y1, y2,
            centroid_x, centroid_y
        )

        fig.canvas.stop_event_loop()
        plt.close(fig)

    fig.canvas.mpl_connect('button_press_event', on_press)
    fig.canvas.mpl_connect('motion_notify_event', on_motion)
    fig.canvas.mpl_connect('button_release_event', on_release)
    fig.canvas.mpl_connect('key_press_event', on_key)

    update()
    plt.show(block=True)

    if result is None:
        raise ValueError("Selection not confirmed.")

    return result