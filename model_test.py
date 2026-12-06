import torch
import torch.nn.functional as F
from Model_CNN import Model_CNN
from colour_classes import rgb_to_lab, lab_to_rgb, class_scores_to_ab, NUM_COLOURS
import matplotlib.pyplot as plt
from PIL import Image
from pathlib import Path
import sys

CHECKPOINT_DIR = "checkpoints_classification"

if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(device)

    # the loss isn't used for testing, but the model stores it (with the colour weights) in the checkpoint,
    # so it has to exist or loading fails. The real weights get loaded from the checkpoint anyway
    loss_fn = torch.nn.CrossEntropyLoss(weight=torch.ones(NUM_COLOURS))
    model = Model_CNN(loss_fn, device, num_colours=NUM_COLOURS)
    model.to(device)

    # load the latest checkpoint
    checkpoints = sorted(Path(CHECKPOINT_DIR).glob("model_epoch_*.pth"), key=lambda p: int(p.stem.split("_")[-1]))
    checkpoint = torch.load(checkpoints[-1], map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    print(f"Loaded model from {checkpoints[-1]}")

    # image to colourize can be passed as argument: python model_test.py my_image.jpg
    image_path = sys.argv[1] if len(sys.argv) > 1 else "test_image3.jpg"
    image = Image.open(image_path).convert("RGB")
    # width and height have to be divisible by 16 (the model halves the image 4 times)
    image = image.crop((0, 0, image.width // 16 * 16, image.height // 16 * 16))

    lab = rgb_to_lab(image).to(device)
    brightness = lab[:1]  # L channel, this is all the model gets to see

    with torch.no_grad():
        scores = model((brightness / 100).unsqueeze(0))
        ab = class_scores_to_ab(scores)
        # the colours come out at 1/4 size, scale them back up to the full image
        ab = F.interpolate(ab, size=brightness.shape[1:], mode="bilinear", align_corners=False)

    # put the original brightness and the predicted colours together
    output_image = lab_to_rgb(torch.cat([brightness, ab[0]]))

    # show grayscale input next to the colourized output
    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    axes[0].imshow(brightness[0].cpu(), cmap="gray")
    axes[0].set_title("input")
    axes[1].imshow(output_image)
    axes[1].set_title("colourized")
    for ax in axes:
        ax.axis("off")
    plt.show()
