"""Download the monkey images using the dataset's own loader script and save them as .jpg
into raw/images/, ready for split_dataset.py.
 
Usage:
    python download_monkeys.py path/to/the_loader_script.py [--config downsized|original]
 
Needs:  pip install "datasets<4" pandas pillow
"""
import argparse
from pathlib import Path
 
from datasets import load_dataset
 
 
def main():
    p = argparse.ArgumentParser()
    p.add_argument("loader", help="the .py loader script that came with the dataset folder")
    p.add_argument("--config", default="downsized", choices=["downsized", "original"],
                   help="downsized = 224x224, ~40 MB (default); original = ~550 MB")
    p.add_argument("--out", default="raw/images")
    a = p.parse_args()
 
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
 
    ds = load_dataset(a.loader, a.config, trust_remote_code=True)
 
    total = 0
    for split, data in ds.items():
        for i, ex in enumerate(data):
            ex["image"].convert("RGB").save(out / f"{split}_{i:04d}.jpg")
            total += 1
    print(f"Saved {total} images to {out}")
 
 
if __name__ == "__main__":
    main()
 