from ultralytics import YOLO
from pathlib import Path

# Project paths
PROJECT_DIR = Path(__file__).resolve().parent.parent
DATASET_YAML = Path(__file__).resolve().parent / "weed_dataset" / "data.yaml"
OUTPUT_DIR = PROJECT_DIR / "runs"

# Model configuration
MODEL_NAME = "yolo26n.pt"
EPOCHS = 50
IMAGE_SIZE = 640
BATCH_SIZE = 16


def main():
    print("=" * 50)
    print("AGRICULTURAL ROVER - WEED DETECTION")
    print("=" * 50)

    if not DATASET_YAML.exists():
        print("\nDataset configuration not found:")
        print(DATASET_YAML)
        print("\nYou can still test the pretrained model using predict.py.")
        print("We will enable training after inspecting the dataset.")
        return

    model = YOLO(MODEL_NAME)

    model.train(
        data=str(DATASET_YAML),
        epochs=EPOCHS,
        imgsz=IMAGE_SIZE,
        batch=8,
        device=0,
        project=str(OUTPUT_DIR),
        name="weed_detection",
        exist_ok=True,
        patience=10,
        plots=True,
        seed=42
    )

    print("\nTraining completed!")


if __name__ == "__main__":
    main()