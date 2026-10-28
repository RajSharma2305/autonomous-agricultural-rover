
import json
import shutil
from pathlib import Path
from collections import Counter

ROOT = Path(__file__).resolve().parent
DATASET = ROOT / "weed_dataset" / "maize_dataset"
OUTPUT = DATASET / "yolo_dataset"

ANNOTATIONS = DATASET / "coco_annotations"
SPLITS = {
    "train": ANNOTATIONS / "train_2022.json",
    "val": ANNOTATIONS / "valid_2022.json",
}

# Keep the original dataset untouched.
IMAGE_DIRS = [
    DATASET / "data",
    DATASET / "testing",
]

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def find_image(filename):
    """Find an image in the original dataset folders."""
    name = Path(filename).name

    for folder in IMAGE_DIRS:
        candidate = folder / name
        if candidate.is_file():
            return candidate

    return None


def convert_split(split, annotation_file):
    if not annotation_file.is_file():
        raise FileNotFoundError(annotation_file)

    with annotation_file.open("r", encoding="utf-8") as file:
        coco = json.load(file)

    images = coco.get("images", [])
    annotations = coco.get("annotations", [])
    categories = coco.get("categories", [])

    if not images or not categories:
        raise ValueError(
            f"{annotation_file.name} has no images or categories."
        )

    # Map COCO category IDs to contiguous YOLO class IDs.
    categories = sorted(categories, key=lambda item: item["id"])
    category_map = {
        category["id"]: index
        for index, category in enumerate(categories)
    }

    split_image_dir = OUTPUT / "images" / split
    split_label_dir = OUTPUT / "labels" / split
    split_image_dir.mkdir(parents=True, exist_ok=True)
    split_label_dir.mkdir(parents=True, exist_ok=True)

    annotations_by_image = {}
    for annotation in annotations:
        annotations_by_image.setdefault(
            annotation["image_id"], []
        ).append(annotation)

    copied = 0
    missing = []
    invalid_boxes = 0
    class_counts = Counter()

    for image_info in images:
        image_id = image_info["id"]
        filename = image_info.get("file_name", "")

        source = find_image(filename)
        if source is None:
            missing.append(filename)
            continue

        width = image_info.get("width")
        height = image_info.get("height")

        if not width or not height:
            raise ValueError(
                f"Missing image dimensions in annotation: {filename}"
            )

        # Prefix with the split to avoid filename collisions.
        output_name = f"{split}_{Path(filename).name}"
        destination = split_image_dir / output_name
        shutil.copy2(source, destination)

        label_path = split_label_dir / (
            Path(output_name).stem + ".txt"
        )

        lines = []

        for annotation in annotations_by_image.get(image_id, []):
            category_id = annotation["category_id"]
            if category_id not in category_map:
                continue

            bbox = annotation.get("bbox", [])
            if len(bbox) != 4:
                invalid_boxes += 1
                continue

            x, y, box_width, box_height = map(float, bbox)

            # COCO bounding boxes are [x, y, width, height].
            x1 = max(0.0, x)
            y1 = max(0.0, y)
            x2 = min(float(width), x + box_width)
            y2 = min(float(height), y + box_height)

            if x2 <= x1 or y2 <= y1:
                invalid_boxes += 1
                continue

            x_center = ((x1 + x2) / 2.0) / width
            y_center = ((y1 + y2) / 2.0) / height
            normalized_width = (x2 - x1) / width
            normalized_height = (y2 - y1) / height

            class_id = category_map[category_id]
            lines.append(
                f"{class_id} {x_center:.6f} {y_center:.6f} "
                f"{normalized_width:.6f} {normalized_height:.6f}"
            )
            class_counts[class_id] += 1

        label_path.write_text(
            "\n".join(lines),
            encoding="utf-8"
        )
        copied += 1

    print(f"\n{split.upper()} conversion")
    print(f"Images copied: {copied}")
    print(f"Images missing: {len(missing)}")
    print(f"Invalid boxes skipped: {invalid_boxes}")
    print(f"Boxes by YOLO class ID: {dict(class_counts)}")

    if missing:
        print("First missing filenames:")
        for filename in missing[:10]:
            print("  ", filename)

    if copied == 0:
        raise RuntimeError(
            f"No images were converted for {split}."
        )

    return categories


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)

    train_categories = convert_split(
        "train", SPLITS["train"]
    )
    val_categories = convert_split(
        "val", SPLITS["val"]
    )

    if [
        (c["id"], c["name"]) for c in train_categories
    ] != [
        (c["id"], c["name"]) for c in val_categories
    ]:
        raise ValueError(
            "Train and validation categories do not match."
        )

    names = [category["name"] for category in train_categories]

    # Use an absolute Windows path for YOLO.
    yaml_path = OUTPUT / "data.yaml"
    dataset_path = OUTPUT.as_posix()

    yaml_lines = [
        f"path: '{dataset_path}'",
        "train: images/train",
        "val: images/val",
        f"nc: {len(names)}",
        "names:",
    ]

    for class_id, name in enumerate(names):
        safe_name = json.dumps(name, ensure_ascii=False)
        yaml_lines.append(f"  {class_id}: {safe_name}")

    yaml_path.write_text(
        "\n".join(yaml_lines) + "\n",
        encoding="utf-8"
    )

    print("\nCONVERSION FINISHED")
    print(f"YOLO dataset: {OUTPUT}")
    print(f"YOLO config:  {yaml_path}")
    print(f"Class names:  {names}")


if __name__ == "__main__":
    main()