from bing_image_downloader import downloader
from queries_for_download import queries
from pathlib import Path

path_name = "raw_dataset"
transformed_dir = Path("transformed_dataset/resized")

dir = Path(path_name)
dir.mkdir(parents=True, exist_ok=True)

for query in queries:
    # skip queries we already have, either raw or already transformed
    if (dir / query).exists():
        print("exists")
        continue
    downloader.download(query, limit=100, output_dir=path_name, adult_filter_off=False)
