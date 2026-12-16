from pathlib import Path
import shutil
import time


def move_images(source, destination, interval):

    destination.mkdir(parents=True, exist_ok=True)

    extensions = {'.jpg', '.jpeg', '.png', '.tif', '.tiff'}

    images = sorted(
        f for f in source.iterdir()
        if f.is_file() and f.suffix.lower() in extensions
    )

    for file in images:

        target = destination / file.name

        if target.exists():
            continue

        shutil.move(str(file), str(target))

        print(f"{time.strftime('%H:%M:%S')} | Moved: {file.name}")

        time.sleep(interval)

    print("All images moved.")


if __name__ == '__main__':

    source = Path('/Users/alexandra/Library/CloudStorage/Dropbox/ARO Engineering Consciousness/Data/Device Dynamics/Camera Videos/111826/2 min/2_min_ON_openlooptest/')
    destination = Path('/Users/alexandra/Library/CloudStorage/Dropbox/ARO Engineering Consciousness/Data/Device Dynamics/Camera Videos/111826/2 min/2_min_ON/')

    interval = 10  # seconds between images

    move_images(source, destination, interval)