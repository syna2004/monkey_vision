"""Split raw/images + raw/labels into dataset/{train,val,test}.

Usage: python split_dataset.py [--train 0.8] [--val 0.1] [--seed 42]
The remainder after train and val goes to test.
"""
import argparse
import random
import shutil
from pathlib import Path

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--raw", default="raw")
    p.add_argument("--out", default="dataset")
    p.add_argument("--train", type=float, default=0.8)
    p.add_argument("--val", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--default-class", type=int, default=0,
                   help="class id given to images with no label file, as one box covering "
                        "the whole image (0 = monkey). Use -1 to treat them as background.")
    a = p.parse_args()

    raw_img = Path(a.raw) / "images"
    raw_lbl = Path(a.raw) / "labels"
    # search subfolders too (e.g. raw/images/n0, n1, ...)
    images = sorted(f for f in raw_img.rglob("*") if f.suffix.lower() in IMG_EXTS)
    if not images:
        raise SystemExit(f"No images found in {raw_img}. Add images and labels first.")

    random.seed(a.seed)
    random.shuffle(images)

    n = len(images)
    n_train = int(n * a.train)
    n_val = int(n * a.val)
    splits = {
        "train": images[:n_train],
        "val": images[n_train:n_train + n_val],
        "test": images[n_train + n_val:],
    }

    missing = 0
    for split, files in splits.items():
        (Path(a.out) / "images" / split).mkdir(parents=True, exist_ok=True)
        (Path(a.out) / "labels" / split).mkdir(parents=True, exist_ok=True)
        for img in files:
            # flatten subfolders; prefix with the folder name so names never clash
            rel = img.relative_to(raw_img)
            name = "_".join(rel.parts)
            stem = Path(name).stem
            shutil.copy2(img, Path(a.out) / "images" / split / name)

            out_lbl = Path(a.out) / "labels" / split / f"{stem}.txt"
            lbl = raw_lbl / rel.with_suffix(".txt")
            if not lbl.exists():
                lbl = raw_lbl / f"{img.stem}.txt"
            if lbl.exists():
                shutil.copy2(lbl, out_lbl)
            else:
                missing += 1
                if a.default_class >= 0:
                    # no label file: one box covering the whole image
                    out_lbl.write_text(f"{a.default_class} 0.5 0.5 1.0 1.0\n")
                else:
                    out_lbl.write_text("")  # background image
        print(f"{split}: {len(files)} images")

    if missing:
        if a.default_class >= 0:
            print(f"{missing} images had no label file -> labeled as class {a.default_class} (whole image).")
        else:
            print(f"{missing} images had no label file (treated as background).")


if __name__ == "__main__":
    main()