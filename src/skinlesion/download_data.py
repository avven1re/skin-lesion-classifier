"""Download the DermaMNIST-C dataset files into data/."""

from urllib.request import urlretrieve
from pathlib import Path

out = Path("data")

image_path = Path("data/dermamnist_corrected_224.npz")
meta_df_path = Path("data/DermaMNIST-C.csv")

paths = [image_path, meta_df_path]
sizes = [1_131_258_316, 747_941]
urls = ["https://zenodo.org/records/12739457/files/dermamnist_corrected_224.npz?download=1",
        "https://zenodo.org/records/12739457/files/DermaMNIST-C.csv?download=1"]

def main() -> None:
    out.mkdir(parents=True, exist_ok=True)
    for path, size, url in zip(paths, sizes, urls, strict=True):
        if not path.is_file() or path.stat().st_size != size:
            print(f"{path.name} Downloading ...")
            urlretrieve(url, path)
            
            if path.stat().st_size == size:
                print(f"{path.name} download complete!")
            else:
                raise RuntimeError(
                    f"{path.name}: expected {size} bytes, got {path.stat().st_size}. " 
                    "Run again."
                )
        else:
            print(f"{path.name} existed already!")
    print("=== End of download_data.py ===")

if __name__ == "__main__":
    
    main()