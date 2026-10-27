
from pathlib import Path
import argparse
from ultralytics import YOLO

PROJECT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_WEIGHTS = PROJECT_DIR / "yolo26n.pt"


def main():
    parser = argparse.ArgumentParser(
        description="Run YOLO weed detection on an image or video."
    )
    parser.add_argument(
        "--source",
        required=True,
        help="Path to an image, video, or folder of images."
    )
    parser.add_argument(
        "--weights",
        default=str(DEFAULT_WEIGHTS),
        help="Path to YOLO model weights."
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=0.25,
        help="Minimum detection confidence."
    )
    args = parser.parse_args()

    model_path = Path(args.weights)
    if not model_path.exists():
        raise FileNotFoundError(
            f"Model weights not found: {model_path}"
        )

    model = YOLO(str(model_path))

    results = model.predict(
        source=args.source,
        conf=args.conf,
        device=0,
        save=True,
        project=str(PROJECT_DIR / "runs" / "predictions"),
        name="weed_detection",
        exist_ok=True
    )

    print(f"Processed {len(results)} image(s).")
    print("Check the runs/predictions/weed_detection folder.")


if __name__ == "__main__":
    main()