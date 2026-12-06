import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from pathlib import Path
from skimage import color

# The colour classes are fixed: the a/b colour plane is cut into 10x10 squares and every square
# that contains at least one real (8-bit RGB) colour is one class. 268 classes in total.
# Each entry is the (a, b) centre of its square.
COLOUR_CLASSES = [
    (-85, 55), (-85, 65), (-85, 75), (-85, 85), (-75, 25), (-75, 35), (-75, 45), (-75, 55), (-75, 65), (-75, 75),
    (-75, 85), (-65, 5), (-65, 15), (-65, 25), (-65, 35), (-65, 45), (-65, 55), (-65, 65), (-65, 75), (-65, 85),
    (-55, -15), (-55, -5), (-55, 5), (-55, 15), (-55, 25), (-55, 35), (-55, 45), (-55, 55), (-55, 65), (-55, 75),
    (-55, 85), (-45, -25), (-45, -15), (-45, -5), (-45, 5), (-45, 15), (-45, 25), (-45, 35), (-45, 45), (-45, 55),
    (-45, 65), (-45, 75), (-45, 85), (-45, 95), (-35, -35), (-35, -25), (-35, -15), (-35, -5), (-35, 5), (-35, 15),
    (-35, 25), (-35, 35), (-35, 45), (-35, 55), (-35, 65), (-35, 75), (-35, 85), (-35, 95), (-25, -45), (-25, -35),
    (-25, -25), (-25, -15), (-25, -5), (-25, 5), (-25, 15), (-25, 25), (-25, 35), (-25, 45), (-25, 55), (-25, 65),
    (-25, 75), (-25, 85), (-25, 95), (-15, -45), (-15, -35), (-15, -25), (-15, -15), (-15, -5), (-15, 5), (-15, 15),
    (-15, 25), (-15, 35), (-15, 45), (-15, 55), (-15, 65), (-15, 75), (-15, 85), (-15, 95), (-5, -55), (-5, -45),
    (-5, -35), (-5, -25), (-5, -15), (-5, -5), (-5, 5), (-5, 15), (-5, 25), (-5, 35), (-5, 45), (-5, 55),
    (-5, 65), (-5, 75), (-5, 85), (-5, 95), (5, -65), (5, -55), (5, -45), (5, -35), (5, -25), (5, -15),
    (5, -5), (5, 5), (5, 15), (5, 25), (5, 35), (5, 45), (5, 55), (5, 65), (5, 75), (5, 85),
    (15, -75), (15, -65), (15, -55), (15, -45), (15, -35), (15, -25), (15, -15), (15, -5), (15, 5), (15, 15),
    (15, 25), (15, 35), (15, 45), (15, 55), (15, 65), (15, 75), (15, 85), (25, -75), (25, -65), (25, -55),
    (25, -45), (25, -35), (25, -25), (25, -15), (25, -5), (25, 5), (25, 15), (25, 25), (25, 35), (25, 45),
    (25, 55), (25, 65), (25, 75), (25, 85), (35, -85), (35, -75), (35, -65), (35, -55), (35, -45), (35, -35),
    (35, -25), (35, -15), (35, -5), (35, 5), (35, 15), (35, 25), (35, 35), (35, 45), (35, 55), (35, 65),
    (35, 75), (45, -95), (45, -85), (45, -75), (45, -65), (45, -55), (45, -45), (45, -35), (45, -25), (45, -15),
    (45, -5), (45, 5), (45, 15), (45, 25), (45, 35), (45, 45), (45, 55), (45, 65), (45, 75), (55, -95),
    (55, -85), (55, -75), (55, -65), (55, -55), (55, -45), (55, -35), (55, -25), (55, -15), (55, -5), (55, 5),
    (55, 15), (55, 25), (55, 35), (55, 45), (55, 55), (55, 65), (55, 75), (65, -105), (65, -95), (65, -85),
    (65, -75), (65, -65), (65, -55), (65, -45), (65, -35), (65, -25), (65, -15), (65, -5), (65, 5), (65, 15),
    (65, 25), (65, 35), (65, 45), (65, 55), (65, 65), (65, 75), (75, -105), (75, -95), (75, -85), (75, -75),
    (75, -65), (75, -55), (75, -45), (75, -35), (75, -25), (75, -15), (75, -5), (75, 5), (75, 15), (75, 25),
    (75, 35), (75, 45), (75, 55), (75, 65), (85, -105), (85, -95), (85, -85), (85, -75), (85, -65), (85, -55),
    (85, -45), (85, -35), (85, -25), (85, -15), (85, -5), (85, 5), (85, 15), (85, 25), (85, 35), (85, 45),
    (85, 55), (85, 65), (95, -75), (95, -65), (95, -55), (95, -45), (95, -35), (95, -25),
]
NUM_COLOURS = len(COLOUR_CLASSES)
GRID_SIZE = 10

# dictionary: grid square (a // 10, b // 10) -> class number
CELL_TO_CLASS = {(a // GRID_SIZE, b // GRID_SIZE): i for i, (a, b) in enumerate(COLOUR_CLASSES)}

# The same dictionary as a lookup table, so the GPU can look up all pixels at once.
# a and b squares go from -11 to 10, so we shift them by 11 to get positions 0 to 21.
# Squares that aren't in the dictionary (shouldn't really happen) point to the closest class.
CELL_OFFSET = 11
CELLS_PER_SIDE = 22
_lookup = []
for a_cell in range(-CELL_OFFSET, CELLS_PER_SIDE - CELL_OFFSET):
    for b_cell in range(-CELL_OFFSET, CELLS_PER_SIDE - CELL_OFFSET):
        if (a_cell, b_cell) in CELL_TO_CLASS:
            _lookup.append(CELL_TO_CLASS[(a_cell, b_cell)])
        else:
            a, b = a_cell * GRID_SIZE + 5, b_cell * GRID_SIZE + 5
            distances = [(a - ca) ** 2 + (b - cb) ** 2 for ca, cb in COLOUR_CLASSES]
            _lookup.append(int(np.argmin(distances)))
CELL_LOOKUP = torch.tensor(_lookup)
COLOUR_CENTRES = torch.tensor(COLOUR_CLASSES, dtype=torch.float32)

REBALANCE_MIX = 0.5     # 0 = weight only by rarity, 1 = all colours weighted equally


def rgb_to_lab(pil_image):
    # PIL image -> tensor of shape (3, H, W) with L in [0, 100] and a, b in about [-110, 110]
    rgb = np.asarray(pil_image.convert("RGB"), dtype=np.float32) / 255
    lab = color.rgb2lab(rgb).astype(np.float32)
    return torch.from_numpy(lab).permute(2, 0, 1)


def lab_to_rgb(lab):
    # tensor (3, H, W) -> numpy RGB image (H, W, 3) in [0, 1]
    lab = lab.permute(1, 2, 0).cpu().numpy().astype(np.float64)
    return np.clip(color.lab2rgb(lab), 0, 1)


def ab_to_class(ab):
    # ab: (..., 2, h, w) -> (..., h, w) class number of every pixel, using the lookup table
    cells = torch.floor(ab / GRID_SIZE).long() + CELL_OFFSET
    cells = cells.clamp(0, CELLS_PER_SIDE - 1)
    a_cells, b_cells = cells.unbind(dim=-3)
    return CELL_LOOKUP.to(ab.device)[a_cells * CELLS_PER_SIDE + b_cells]


def class_scores_to_ab(scores, temperature=0.38):
    # scores: (B, NUM_COLOURS, h, w) model output -> (B, 2, h, w) a/b colours
    # temperature < 1 makes the probabilities "sharper" before averaging:
    #   temperature = 1   -> plain average of all colours (smooth but dull)
    #   temperature -> 0  -> just the most likely colour (vivid but patchy)
    probs = F.softmax(scores / temperature, dim=1)
    return torch.einsum("bqhw,qc->bchw", probs, COLOUR_CENTRES.to(scores.device))


def count_colour_weights(dataset_dir="transformed_dataset"):
    # count how often every colour class shows up in the training images,
    # then give rare colours a bigger weight so the model doesn't just predict grey/brown everywhere
    counts = torch.zeros(NUM_COLOURS)
    for path in sorted(Path(dataset_dir).glob("*/*/*.jpg")):
        image = Image.open(path).convert("RGB")
        image.thumbnail((64, 64))  # small is enough for counting colours
        classes = ab_to_class(rgb_to_lab(image)[1:])
        counts += torch.bincount(classes.flatten(), minlength=NUM_COLOURS)

    probability = counts / counts.sum()
    weights = 1 / ((1 - REBALANCE_MIX) * probability + REBALANCE_MIX / NUM_COLOURS)
    weights = weights / (probability * weights).sum()  # so the average weight per pixel stays 1
    # print(f"colours that never show up: {(counts == 0).sum().item()}")
    return weights
