import os
import yaml
import numpy as np
import cv2
import config

# ==============================================================================
# SMART CLASSROOM -- CUSTOM MODEL TRAINING PIPELINE
# ==============================================================================
# Demonstrates transfer learning with YOLOv8. Generates a tiny mock dataset,
# creates a YAML config, and fine-tunes the pretrained yolov8n.pt model on
# our 15 classroom classes.
#
# This is a DEMO pipeline -- the real detection power comes from the pretrained
# COCO model. This script proves you understand how training works (viva).


def _generate_dataset(dataset_dir):
    """
    Creates a small synthetic dataset (coloured shapes with YOLO annotations)
    so training runs offline without downloading anything.

    Args:
        dataset_dir (str): Root directory for the dataset.
    """
    dirs = {
        'ti': os.path.join(dataset_dir, "images", "train"),
        'tl': os.path.join(dataset_dir, "labels", "train"),
        'vi': os.path.join(dataset_dir, "images", "val"),
        'vl': os.path.join(dataset_dir, "labels", "val"),
    }
    for d in dirs.values():
        os.makedirs(d, exist_ok=True)

    def _img(shape_fn, bg, path):
        img = np.full((320, 320, 3), bg, dtype=np.uint8)
        shape_fn(img)
        cv2.imwrite(path, img)

    # training images (5)
    _img(lambda i: cv2.circle(i, (160, 160), 60, (255, 230, 0), -1),
         [40, 40, 40], os.path.join(dirs['ti'], "t1.jpg"))
    _img(lambda i: cv2.rectangle(i, (80, 80), (240, 240), (80, 80, 255), -1),
         [60, 40, 40], os.path.join(dirs['ti'], "t2.jpg"))
    _img(lambda i: cv2.rectangle(i, (60, 60), (260, 280), (200, 100, 50), -1),
         [30, 30, 60], os.path.join(dirs['ti'], "t3.jpg"))
    _img(lambda i: cv2.ellipse(i, (160, 160), (30, 80), 0, 0, 360, (0, 200, 120), -1),
         [20, 40, 20], os.path.join(dirs['ti'], "t4.jpg"))
    _img(lambda i: cv2.rectangle(i, (90, 80), (230, 260), (150, 50, 200), -1),
         [50, 20, 50], os.path.join(dirs['ti'], "t5.jpg"))

    # training labels
    labels_train = [
        ("t1.txt", "0 0.5 0.5 0.375 0.375"),    # person
        ("t2.txt", "2 0.5 0.5 0.5 0.5"),          # laptop
        ("t3.txt", "1 0.5 0.53 0.625 0.69"),      # chair
        ("t4.txt", "4 0.5 0.5 0.19 0.5"),          # bottle
        ("t5.txt", "10 0.5 0.53 0.44 0.56"),       # backpack
    ]
    for fname, line in labels_train:
        with open(os.path.join(dirs['tl'], fname), "w") as f:
            f.write(line + "\n")

    # validation images (2)
    _img(lambda i: cv2.circle(i, (160, 160), 40, (0, 180, 255), -1),
         [40, 60, 40], os.path.join(dirs['vi'], "v1.jpg"))
    _img(lambda i: cv2.rectangle(i, (80, 110), (240, 210), (255, 180, 80), -1),
         [40, 40, 60], os.path.join(dirs['vi'], "v2.jpg"))

    labels_val = [
        ("v1.txt", "5 0.5 0.5 0.25 0.25"),   # cup
        ("v2.txt", "6 0.5 0.5 0.5 0.31"),     # book
    ]
    for fname, line in labels_val:
        with open(os.path.join(dirs['vl'], fname), "w") as f:
            f.write(line + "\n")

    print("  [OK] Mock dataset generated (7 images)")


def _generate_yaml(yaml_path, dataset_dir):
    """Writes the YAML config that tells YOLO where to find our dataset."""
    data = {
        'path': os.path.abspath(dataset_dir),
        'train': os.path.join('images', 'train'),
        'val':   os.path.join('images', 'val'),
        'names': {i: n for i, n in enumerate(config.CUSTOM_CLASSES)},
    }
    with open(yaml_path, 'w') as f:
        yaml.safe_dump(data, f, default_flow_style=False)
    print(f"  [OK] YAML config written -> {os.path.basename(yaml_path)}")


def run_training():
    """
    Full training workflow:
      1. Generate synthetic dataset
      2. Write YAML config
      3. Load pretrained yolov8n.pt
      4. Fine-tune for 5 epochs on CPU
      5. Copy best weights to models/best.pt
    """
    dataset_dir = os.path.join(config.DATASETS_DIR, "classroom_sample")
    yaml_path   = os.path.join(config.BASE_DIR, "coco_15class.yaml")
    weights_src = os.path.join(config.BASE_DIR, "runs", "train",
                               "yolo_classroom", "weights", "best.pt")


    print("\n" + "="*60)
    print("  SMART CLASSROOM -- TRANSFER LEARNING")
    print("="*60)

    # Step 1
    print("\n  STEP 1/3  Preparing dataset ...")
    _generate_dataset(dataset_dir)
    _generate_yaml(yaml_path, dataset_dir)

    # Step 2
    print("\n  STEP 2/3  Loading pretrained YOLOv8n ...")
    from ultralytics import YOLO
    model = YOLO("yolov8n.pt")
    print("  [OK] Model loaded")

    # Step 3
    print("\n  STEP 3/3  Training (5 epochs on CPU) ...")
    print("            This may take 2-5 minutes.\n")

    try:
        model.train(
            data     = yaml_path,
            epochs   = 5,        # one full pass = one epoch
            imgsz    = 320,      # small image = fast on CPU
            batch    = 1,        # 1 image at a time (tiny dataset)
            device   = "cpu",    # works on any machine
            workers  = 0,        # avoids Windows multiprocessing errors
            patience = 3,        # stop early if loss stops improving
            verbose  = True,     # show progress
            project  = os.path.join(config.BASE_DIR, "runs", "train"),
            name     = "yolo_classroom",
            exist_ok = True,
        )
    except Exception as e:
        print(f"\n  [ERROR] Training failed: {e}")
        return

    # Show where weights were saved (stays inside runs/ only)
    if os.path.exists(weights_src):
        print(f"\n  [OK] Weights saved -> runs/train/yolo_classroom/weights/best.pt")
    else:
        print(f"\n  [WARN] best.pt not found at expected path.")

    print("\n" + "="*60)
    print("  TRAINING DEMO COMPLETE")
    print("  Webcam detection (Option 1) always uses the full")
    print("  pretrained yolov8n.pt for best real-world accuracy.")
    print("="*60 + "\n")


if __name__ == "__main__":
    run_training()
