"""Train a YOLO model on the custom dataset defined in data.yaml."""
from ultralytics import YOLO

# Model size: yolo11n (fastest) < s < m < l < x (most accurate)
MODEL = "yolo11n.pt"   # pretrained weights, downloaded automatically
DATA = "data.yaml"


def main():
    model = YOLO(MODEL)
    model.train(
        data=DATA,
        epochs=100,
        imgsz=640,
        batch=16,        # lower this if you run out of memory; -1 = auto
        patience=20,     # stop early if no improvement for 20 epochs
        workers=4,
        device=None,     # None = auto (GPU if available); or 0, "cpu", "mps"
        project="runs/detect",
        name="train",
        # augmentation (defaults are fine to start with)
        # fliplr=0.5, mosaic=1.0, hsv_h=0.015,
    )
    metrics = model.val()
    print("mAP50-95:", metrics.box.map)
    print("mAP50:", metrics.box.map50)


if __name__ == "__main__":
    main()
