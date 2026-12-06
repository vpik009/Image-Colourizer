import torch
import torch.nn.functional as F
from Model_CNN import Model_CNN
from colour_classes import rgb_to_lab, ab_to_class, count_colour_weights, NUM_COLOURS
from torchvision import transforms
from torchvision.datasets import ImageFolder
from torch.utils.data import DataLoader, Subset
from pathlib import Path
import os

# new folder, the old checkpoints (RGB output) don't fit the classification model
CHECKPOINT_DIR = "checkpoints_classification"
os.makedirs(CHECKPOINT_DIR, exist_ok=True)  # make checkpoint dir if doesnt already exist

VALIDATION_SHARE = 0.1  # 10% of the images are only used to check the model, never to train it
BATCH_SIZE = 16  # 30 doesn't fit in the 8GB of GPU memory with the bigger model


def prepare_batch(lab_images, device):
    lab_images = lab_images.to(device)
    # input: only the brightness (L), scaled from [0, 100] to [0, 1]
    inputs = lab_images[:, :1] / 100
    # target: the colour class of every pixel, at 1/4 size to match the model output
    ab_small = F.avg_pool2d(lab_images[:, 1:], 4)
    targets = ab_to_class(ab_small)
    return inputs, targets


if __name__ == "__main__":

    # every time an image is loaded we cut a random 256x256 square out of it and flip it half of the time,
    # so the model sees a slightly different version of each image every epoch.
    # at the end the image is converted to Lab (L = brightness, a/b = colour)
    train_transform = transforms.Compose([
        transforms.RandomCrop(256),
        transforms.RandomHorizontalFlip(),
        rgb_to_lab
    ])
    # validation images always get the same crop (the middle) and no flip, so the validation loss
    # of different epochs can be compared fairly
    validation_transform = transforms.Compose([
        transforms.CenterCrop(256),
        rgb_to_lab
    ])
    train_images = ImageFolder(root="transformed_dataset", transform=train_transform)
    validation_images = ImageFolder(root="transformed_dataset", transform=validation_transform)

    # split the images into train and validation. The fixed seed makes sure it's the same split
    # every time, otherwise after loading a checkpoint the model would get validated on images it trained on
    shuffled = torch.randperm(len(train_images), generator=torch.Generator().manual_seed(42)).tolist()
    num_validation = int(len(shuffled) * VALIDATION_SHARE)
    train_dataset = Subset(train_images, shuffled[num_validation:])
    validation_dataset = Subset(validation_images, shuffled[:num_validation])
    print(f"Train images: {len(train_dataset)}, validation images: {len(validation_dataset)}")

    data_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=4)  # DataLoader makes it easier to deal with batches.
    validation_loader = DataLoader(validation_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=4)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(device)

    # how much each colour class counts in the loss (rare colours count more), counted from the training images
    print(f"Number of colour classes: {NUM_COLOURS}")
    print("Counting colours in the training images...")
    colour_weights = count_colour_weights("transformed_dataset")
    loss_fn = torch.nn.CrossEntropyLoss(weight=colour_weights.to(device))

    model = Model_CNN(loss_fn, device, num_colours=NUM_COLOURS)
    model.to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=0.0005)
    model.optim = optimizer  # Attach optimizer to model

    # load the latest checkpoint (if any)
    start_epoch = 0
    checkpoints = sorted(Path(CHECKPOINT_DIR).glob("model_epoch_*.pth"), key=lambda p: int(p.stem.split("_")[-1]))
    if checkpoints:
        checkpoint = torch.load(checkpoints[-1], map_location=device)
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        start_epoch = checkpoint["epoch"]
        print(f"Loaded model from {checkpoints[-1]}")
    else:
        print("No checkpoint found, starting from scratch")

    # train the model
    print(f"Number of batches: {len(data_loader)}")
    epochs = 300
    print("\nTraining the model...")
    for i in range(start_epoch, epochs):
        print(f"Epoch {i}")
        model.train()
        total_loss = 0
        processed_batches = 0
        for batch_idx, (lab_images, _) in enumerate(data_loader):
            inputs, targets = prepare_batch(lab_images, device)
            output = model(inputs)
            model.optim.zero_grad()
            loss = model.regularization_loss(output, targets, lambda_l2=0)  # calculate loss with regularization
            # print(f"Batch {batch_idx} - Loss: {loss.item():.6f}")
            loss.backward()
            model.optim.step()

            processed_batches += 1
            total_loss += loss.item()

        train_loss = total_loss / processed_batches

        # check the model on the validation images (no learning here, just measuring)
        model.eval()
        validation_total = 0
        with torch.no_grad():
            for lab_images, _ in validation_loader:
                inputs, targets = prepare_batch(lab_images, device)
                validation_total += model.loss(model(inputs), targets).item()
        validation_loss = validation_total / len(validation_loader)

        # if train loss keeps going down but validation loss goes up, the model is memorising the train images
        print(f"epoch {i} - train loss: {train_loss:.4f}, validation loss: {validation_loss:.4f}")
        # save the model every epoch
        epoch_save_path = os.path.join(CHECKPOINT_DIR, f"model_epoch_{i}.pth")
        torch.save({
            "epoch": i + 1,  # save next epoch to start from
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "train_loss": train_loss,
            "validation_loss": validation_loss,
        }, epoch_save_path)
        print(f"Saved epoch checkpoint: {epoch_save_path}")
