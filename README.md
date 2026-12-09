# YOLO Custom Object Detection Template

Train an Ultralytics YOLO model on your own images. Folders are empty until you add data.

## Structure

```
yolo_project/
├── data.yaml              # dataset config (edit class names here)
├── requirements.txt
├── train.py               # train the model
├── predict.py             # run inference on new images
├── split_dataset.py       # split raw images/labels into train/val/test
├── raw/
│   ├── images/            # <- drop ALL your images here first
│   └── labels/            # <- drop matching .txt label files here
└── dataset/
    ├── images/{train,val,test}/
    └── labels/{train,val,test}/
```

## Workflow

1. **Set up**: `pip install -r requirements.txt`
2. **Define classes**: edit `names` in `data.yaml`.
3. **Collect images** and put them in `raw/images/`.
4. **Label them** with a tool such as Label Studio, CVAT, Roboflow or labelImg. Export in **YOLO format**. Each image `cat1.jpg` needs `cat1.txt` in `raw/labels/`, one line per object:
   ```
   <class_id> <x_center> <y_center> <width> <height>
   ```
   All coordinates are normalized to 0-1. Class IDs start at 0 and follow the order in `data.yaml`.
5. **Split**: `python split_dataset.py` (default 80/10/10).
6. **Train**: `python train.py`
7. **Predict**: `python predict.py --source path/to/images --weights runs/detect/train/weights/best.pt`

## Tips

- Aim for at least 100-300 labeled images per class to start; more is better.
- Include varied lighting, angles, backgrounds and object sizes.
- Include some images with no objects (empty label file) to reduce false positives.
- If training is slow or runs out of memory, lower `batch` or `imgsz` in `train.py`, or use a smaller model (`yolo11n.pt`).
- Check `runs/detect/train/results.png` and the confusion matrix to see how training went.
