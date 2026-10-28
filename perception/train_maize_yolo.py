
from pathlib import Path
import sys

import torch
import yaml
from ultralytics import YOLO


def main():
    # ========================================================
    # 1. PATHS
    # ========================================================

    project_root = Path(__file__).resolve().parent.parent

    dataset_dir = (
        project_root
        / "perception"
        / "weed_dataset"
        / "maize_dataset"
        / "yolo_dataset"
    )

    dataset_yaml = dataset_dir / "data.yaml"
    model_weights = project_root / "yolo26n.pt"

    output_dir = project_root / "runs" / "weed_detection"

    # ========================================================
    # 2. TRAINING SETTINGS
    # ========================================================

    epochs = 50
    image_size = 640
    batch_size = 8

    # Avoid Windows multiprocessing startup errors.
    workers = 0

    device = 0 if torch.cuda.is_available() else "cpu"

    print("=" * 60)
    print("AUTONOMOUS AGRICULTURAL ROVER")
    print("MAIZE AND WEED DETECTION - YOLO TRAINING")
    print("=" * 60)

    print(f"\nDataset: {dataset_dir}")
    print(f"Configuration: {dataset_yaml}")
    print(f"Pretrained weights: {model_weights}")

    # ========================================================
    # 3. VALIDATE FILES
    # ========================================================

    if not dataset_dir.is_dir():
        raise FileNotFoundError(
            f"Dataset directory not found:\n{dataset_dir}"
        )

    if not dataset_yaml.is_file():
        raise FileNotFoundError(
            f"Dataset YAML not found:\n{dataset_yaml}"
        )

    if not model_weights.is_file():
        raise FileNotFoundError(
            f"YOLO weights not found:\n{model_weights}"
        )

    # ========================================================
    # 4. PREPARE DATASET CONFIGURATION
    # ========================================================

    with dataset_yaml.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    if not isinstance(config, dict):
        raise ValueError("data.yaml is not a valid YAML configuration.")

    if "train" not in config or "val" not in config:
        raise ValueError(
            "data.yaml must contain both 'train' and 'val' entries."
        )

    # Resolve image paths relative to the converted dataset folder.
    config["path"] = str(dataset_dir.resolve())

    names = config.get("names", ["Weeds", "Maize"])

    if isinstance(names, dict):
        names = [names[key] for key in sorted(names)]

    if len(names) != 2:
        raise ValueError(
            f"Expected 2 classes (Weeds, Maize), found: {names}"
        )

    config["names"] = names
    config["nc"] = len(names)

    fixed_yaml = dataset_dir / "data_train.yaml"

    with fixed_yaml.open("w", encoding="utf-8") as file:
        yaml.safe_dump(config, file, sort_keys=False)

    print("\nClasses:")
    for index, name in enumerate(names):
        print(f"  {index}: {name}")

    print(f"\nTraining images: {config['train']}")
    print(f"Validation images: {config['val']}")

    # ========================================================
    # 5. GPU INFORMATION
    # ========================================================

    print("\n" + "-" * 60)
    print("COMPUTE DEVICE")
    print("-" * 60)

    if torch.cuda.is_available():
        print("CUDA: Available")
        print("GPU:", torch.cuda.get_device_name(0))
    else:
        print("CUDA: Not available; using CPU.")

    print("Selected device:", device)

    # ========================================================
    # 6. LOAD MODEL
    # ========================================================

    print("\nLoading pretrained YOLO model...")
    model = YOLO(str(model_weights))
    print("Model loaded successfully.")

    # ========================================================
    # 7. TRAIN MODEL
    # ========================================================

    print("\nStarting training...")
    print(f"Epochs: {epochs}")
    print(f"Image size: {image_size}")
    print(f"Batch size: {batch_size}")
    print(f"Workers: {workers}")
    print(f"Output: {output_dir}")

    model.train(
        data=str(fixed_yaml.resolve()),
        epochs=epochs,
        imgsz=image_size,
        batch=batch_size,
        workers=workers,
        device=device,
        project=str(output_dir),
        name="maize_weed_yolo",
        exist_ok=True,
        pretrained=True,
        patience=10,
        save=True,
        plots=True,
        seed=42,
        verbose=True,
    )

    # ========================================================
    # 8. DISPLAY RESULTS
    # ========================================================

    run_dir = output_dir / "maize_weed_yolo"
    best_model = run_dir / "weights" / "best.pt"
    last_model = run_dir / "weights" / "last.pt"

    print("\n" + "=" * 60)
    print("TRAINING FINISHED")
    print("=" * 60)

    if best_model.is_file():
        print(f"Best model:\n{best_model}")
    else:
        print("Best model file was not found. Check the training logs.")

    if last_model.is_file():
        print(f"\nLast checkpoint:\n{last_model}")

    print(f"\nTraining metrics and plots:\n{run_dir}")


if __name__ == "__main__":
    main()
