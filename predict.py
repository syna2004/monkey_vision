"""Run a trained YOLO model on images, a folder, or a video."""
import argparse
from ultralytics import YOLO


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--weights", default="runs/detect/runs/detect/train-10/weights/best.pt")
    p.add_argument("--source", required=True, help="image, folder, video, or 0 for webcam")
    p.add_argument("--conf", type=float, default=0.25, help="confidence threshold")
    args = p.parse_args()

    model = YOLO(args.weights)
    results = model.predict(
        source=args.source,
        conf=args.conf,
        save=True,        # saves annotated outputs to runs/detect/predict*
        save_txt=True,    # saves boxes as YOLO-format txt
    )
    for r in results:
        for box in r.boxes:
            cls = int(box.cls)
            print(f"{r.path}: {model.names[cls]} {float(box.conf):.2f} {box.xyxy[0].tolist()}")


if __name__ == "__main__":
    main()
