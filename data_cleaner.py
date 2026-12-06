from PIL import Image
from pathlib import Path
import numpy as np
import shutil

# Goes through raw_dataset and moves images that are bad for training into raw_dataset_rejected/<reason>/
# Nothing is deleted, so the rejected images can still be checked by hand and moved back.

RAW_DIR = Path("raw_dataset")
REJECTED_DIR = Path("raw_dataset_rejected")

MIN_SIDE = 200          # smaller images would have to be upscaled, which makes them blurry
MAX_ASPECT = 2.5        # very wide/tall images are usually banners or panoramas
MIN_COLOUR = 12         # average colourfulness, below this the image is basically grayscale (or sepia)
MIN_BRIGHTNESS = 35     # mostly black images (night sky, space)
MAX_BRIGHTNESS = 225    # mostly white images (logos, product shots on white)
MAX_FLAT_AREA = 0.35    # if one exact colour covers this much of the image it's probably a drawing/graphic


def image_hash(small_gray):
    # tiny "average hash": 8x8 grayscale, each pixel brighter than average or not
    pixels = np.asarray(small_gray.resize((8, 8)), dtype=float)
    return tuple((pixels > pixels.mean()).flatten())


def check_image(path, seen_hashes):
    try:
        image = Image.open(path)
        image = image.convert("RGB")  # for gifs this takes the first frame
    except Exception:
        return "broken"

    width, height = image.size
    if min(width, height) < MIN_SIDE:
        return "too_small"
    if max(width, height) / min(width, height) > MAX_ASPECT:
        return "bad_aspect"

    # work on a small copy, it's much faster and good enough for these checks
    small = image.resize((128, 128))
    pixels = np.asarray(small, dtype=float)

    colourfulness = (pixels.max(axis=2) - pixels.min(axis=2)).mean()
    if colourfulness < MIN_COLOUR:
        return "grayscale"

    brightness = pixels.mean()
    if brightness < MIN_BRIGHTNESS:
        return "too_dark"
    if brightness > MAX_BRIGHTNESS:
        return "too_bright"

    # photos almost never have big areas of one exact colour, drawings and graphics do
    _, counts = np.unique(pixels.reshape(-1, 3), axis=0, return_counts=True)
    if counts.max() / counts.sum() > MAX_FLAT_AREA:
        return "graphic"

    h = image_hash(small.convert("L"))
    if h in seen_hashes:
        return "duplicate"
    seen_hashes.add(h)

    return None  # image is fine


if __name__ == "__main__":
    seen_hashes = set()
    reason_counts = {}
    kept = 0

    for path in sorted(RAW_DIR.glob("*/*")):
        reason = check_image(path, seen_hashes)
        if reason is None:
            kept += 1
            continue
        reason_counts[reason] = reason_counts.get(reason, 0) + 1
        # keep the query name in the file name so it can be moved back if needed
        target = REJECTED_DIR / reason / f"{path.parent.name}__{path.name}"
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(path), str(target))
        # print(f"{reason}: {path}")

    print(f"kept: {kept}")
    for reason, count in sorted(reason_counts.items()):
        print(f"rejected ({reason}): {count}")
