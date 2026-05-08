import zipfile
from pathlib import Path
from urllib.request import urlretrieve

COCO128_URL = 'https://github.com/ultralytics/yolov5/releases/download/v1.0/coco128.zip'

def download_coco128():
    """Downloads the COCO128 dataset."""
    download_dir = Path('datasets')
    download_dir.mkdir(exist_ok=True)
    
    zip_path = download_dir / 'coco128.zip'
    
    if not (download_dir / 'coco128').exists():
        print("Downloading COCO128 dataset...")
        urlretrieve(COCO128_URL, zip_path)
        print("Extracting COCO128 dataset...")
        with zipfile.ZipFile(zip_path) as archive:
            archive.extractall(download_dir)
        print("Download complete.")
    else:
        print("COCO128 dataset already exists.")

    return download_dir / 'coco128'

if __name__ == "__main__":
    data_path = download_coco128()
    print(f"Data is ready at: {data_path.absolute()}")
