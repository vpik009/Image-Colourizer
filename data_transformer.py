from PIL import Image
from torchvision import transforms
from queries_for_download import queries
from pathlib import Path

# shrink so the shorter side is 256 and keep the proportions (no stretching).
# the random 256x256 crop happens later during training (model_train.py)
resize = transforms.Resize(256)

if __name__ == "__main__":
    # create the necessary directories
    print("Transforming data...")
    output_resized_dir = Path("transformed_dataset/resized")
    output_resized_dir.mkdir(parents=True, exist_ok=True)

    for query in queries:
        resized_query_dir = output_resized_dir / query
        # skip queries that were already transformed (and maybe manually filtered), so we don't overwrite them
        if resized_query_dir.exists():
            continue
        resized_query_dir.mkdir(parents=True, exist_ok=True)

        # begin processing images
        # bing saves images with different extensions (jpg, png, jpeg...), so take every file in the folder
        for image_path in sorted(Path(f"raw_dataset/{query}").glob("Image_*")):
            try:
                image = Image.open(image_path).convert("RGB")  # open and convert Image to RGB with 3 channels
                resized_image = resize(image)
                resized_image.save(resized_query_dir / f"{image_path.stem}.jpg")
            except Exception as e:
                # print(f"skipping {image_path}: {e}")
                continue  # some downloads are broken or not real images, so we skip them
    print("Data transformation complete")
