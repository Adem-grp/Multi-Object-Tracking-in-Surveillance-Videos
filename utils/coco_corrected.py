import os
import json
import shutil
import time
from pathlib import Path

import torch
import yaml
from ultralytics import YOLO


# ============================================================
# MODEL WEIGHTS
# ============================================================

# Ultralytics automatically downloads the official COCO-pretrained
# weights if they are not already available locally.
WEIGHTS = Path("yolo11m.pt")


# ============================================================
# PATHS
# ============================================================

# Original GMOT validation split. The original files are not modified.
VAL_IMAGES = Path(r"D:\datasets\gmot_yolo\val\images")
VAL_LABELS = Path(r"D:\datasets\gmot_yolo\val\labels")

# Separate output directory for the COCO-compatible validation copy.
OUTPUT_ROOT = Path(r"D:\datasets\gmot_coco_baseline_val")

OUTPUT_IMAGES = OUTPUT_ROOT / "val" / "images"
OUTPUT_LABELS = OUTPUT_ROOT / "val" / "labels"
DATA_YAML = OUTPUT_ROOT / "coco_val.yaml"

RESULTS_FILE = OUTPUT_ROOT / "coco_baseline_corrected.json"


# ============================================================
# EVALUATION SETTINGS
# ============================================================

# CUDA is checked at runtime. If available, GPU 0 is used.
# Otherwise, evaluation falls back to CPU.
DEVICE = 0

BATCH_SIZE = 16
IMAGE_SIZE = 640

# Keep the inference settings used in the previous validation.
CONFIDENCE = 0.01
IOU = 0.6
MAX_DET = 500


# ============================================================
# GMOT -> COCO CLASS MAPPING
# ============================================================

# GMOT project IDs -> original COCO IDs:
# GMOT 0 airplane -> COCO 4
# GMOT 3 bird     -> COCO 14
# GMOT 4 boat     -> COCO 8
# GMOT 6 person   -> COCO 0
# GMOT 9 car      -> COCO 2

GMOT_TO_COCO = {
    0: 4,
    3: 14,
    4: 8,
    6: 0,
    9: 2,
}

# These are the only categories with direct counterparts in COCO.
COCO_CLASSES = sorted(GMOT_TO_COCO.values())


# ============================================================
# CUDA DIAGNOSTICS
# ============================================================

def check_cuda():
    """Print whether this PyTorch installation can access CUDA."""

    print("\n========== CUDA CHECK ==========")
    print(f"PyTorch version: {torch.__version__}")
    print(f"CUDA version used by PyTorch: {torch.version.cuda}")
    print(f"PyTorch CUDA available: {torch.cuda.is_available()}")

    if torch.cuda.is_available():
        gpu_count = torch.cuda.device_count()
        current_gpu = torch.cuda.current_device()

        print(f"GPU count: {gpu_count}")
        print(f"Current GPU index: {current_gpu}")
        print(f"Current GPU name: {torch.cuda.get_device_name(current_gpu)}")

        # Use the current CUDA device explicitly for PyTorch memory APIs.
        torch.cuda.set_device(current_gpu)
        selected_device = current_gpu
    else:
        print("CUDA is NOT available to this PyTorch environment.")
        print("The evaluation will run on CPU.")
        selected_device = "cpu"

    print("================================\n")
    return selected_device


# ============================================================
# VALIDATE PATHS AND MODEL CLASS DEFINITIONS
# ============================================================

def check_inputs():
    if not WEIGHTS.exists():
        raise FileNotFoundError(
            f"Model weights not found after attempting to load them: {WEIGHTS}"
        )

    if not VAL_IMAGES.exists():
        raise FileNotFoundError(f"Validation images not found: {VAL_IMAGES}")

    if not VAL_LABELS.exists():
        raise FileNotFoundError(f"Validation labels not found: {VAL_LABELS}")


def check_coco_classes(model):
    expected = {
        4: "airplane",
        14: "bird",
        8: "boat",
        0: "person",
        2: "car",
    }

    for coco_id, expected_name in expected.items():
        actual_name = model.names[coco_id]

        if actual_name.lower() != expected_name:
            raise ValueError(
                f"Unexpected COCO class at ID {coco_id}: "
                f"expected {expected_name}, got {actual_name}"
            )

    print("\nCOCO class mapping verified:")
    for coco_id in COCO_CLASSES:
        print(f"{coco_id}: {model.names[coco_id]}")


# ============================================================
# CREATE A SEPARATE COCO-COMPATIBLE VALIDATION DATASET
# ============================================================

def create_coco_validation_dataset(model):
    OUTPUT_IMAGES.mkdir(parents=True, exist_ok=True)
    OUTPUT_LABELS.mkdir(parents=True, exist_ok=True)

    image_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

    image_files = sorted(
        p for p in VAL_IMAGES.rglob("*")
        if p.is_file() and p.suffix.lower() in image_extensions
    )

    if not image_files:
        raise RuntimeError(f"No validation images found in: {VAL_IMAGES}")

    print(f"\nFound {len(image_files)} validation images.")

    class_counts = {}
    ignored_counts = {}
    missing_label_count = 0

    for image_path in image_files:
        relative_path = image_path.relative_to(VAL_IMAGES)

        source_label = VAL_LABELS / relative_path.with_suffix(".txt")

        target_image = OUTPUT_IMAGES / relative_path
        target_label = OUTPUT_LABELS / relative_path.with_suffix(".txt")

        target_image.parent.mkdir(parents=True, exist_ok=True)
        target_label.parent.mkdir(parents=True, exist_ok=True)

        # Copy or hard-link the image. The original image is not changed.
        if not target_image.exists():
            try:
                os.link(image_path, target_image)
            except OSError:
                shutil.copy2(image_path, target_image)

        converted_lines = []

        if source_label.exists():
            with open(source_label, "r", encoding="utf-8") as f:
                for line_number, line in enumerate(f, start=1):
                    line = line.strip()

                    if not line:
                        continue

                    parts = line.split()

                    if len(parts) != 5:
                        raise ValueError(
                            f"Invalid YOLO label format: "
                            f"{source_label}, line {line_number}"
                        )

                    try:
                        original_id = int(parts[0])
                    except ValueError as exc:
                        raise ValueError(
                            f"Invalid class ID in {source_label}, "
                            f"line {line_number}: {parts[0]}"
                        ) from exc

                    # Ignore GMOT categories without a direct COCO counterpart.
                    if original_id not in GMOT_TO_COCO:
                        ignored_counts[original_id] = (
                            ignored_counts.get(original_id, 0) + 1
                        )
                        continue

                    coco_id = GMOT_TO_COCO[original_id]

                    # Preserve the original bounding-box coordinates.
                    parts[0] = str(coco_id)
                    converted_lines.append(" ".join(parts))

                    class_counts[coco_id] = class_counts.get(coco_id, 0) + 1
        else:
            missing_label_count += 1

        # Empty label files are valid for images without annotations
        # in the five evaluated categories.
        with open(target_label, "w", encoding="utf-8") as f:
            f.write("\n".join(converted_lines))

    print("\nConverted validation annotations:")
    for coco_id in COCO_CLASSES:
        print(
            f"{model.names[coco_id]} (COCO ID {coco_id}): "
            f"{class_counts.get(coco_id, 0)}"
        )

    print("\nIgnored GMOT categories (by original GMOT class ID):")
    print(ignored_counts)
    print(f"Images without original label files: {missing_label_count}")

    return len(image_files), class_counts, ignored_counts


# ============================================================
# CREATE COCO YAML
# ============================================================

def create_yaml(model):
    data = {
        "path": str(OUTPUT_ROOT),
        "train": "val/images",
        "val": "val/images",
        "nc": len(model.names),
        "names": model.names,
    }

    with open(DATA_YAML, "w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, sort_keys=False)

    print(f"\nEvaluation YAML created: {DATA_YAML}")

    # Verify the file that was actually written
    with open(DATA_YAML, "r", encoding="utf-8") as f:
        print("\n========== YAML CONTENT ==========")
        print(f.read())
        print("==================================")


# ============================================================
# EVALUATION
# ============================================================

def evaluate(model, device):
    print("\nStarting COCO baseline validation...")

    if device != "cpu" and torch.cuda.is_available():
        # PyTorch memory functions receive the actual current device index,
        # rather than the Ultralytics device setting.
        cuda_device = torch.cuda.current_device()
        torch.cuda.reset_peak_memory_stats(cuda_device)
    else:
        cuda_device = None

    start_time = time.time()

    results = model.val(
        data=str(DATA_YAML),
        split="val",
        imgsz=IMAGE_SIZE,
        conf=CONFIDENCE,
        iou=IOU,
        max_det=MAX_DET,
        batch=BATCH_SIZE,
        device=device,
        classes=COCO_CLASSES,
        agnostic_nms=False,
        save=False,
        plots=False,
        project=str(OUTPUT_ROOT / "runs"),
        name="coco_corrected_validation",
        exist_ok=True,
    )
    # Print per-class validation metrics
    print("\n========== PER-CLASS METRICS ==========")

    box = results.box

    for i, class_id in enumerate(box.ap_class_index):
        class_id = int(class_id)
        class_name = results.names[class_id]

        print(f"\nClass: {class_name} (COCO ID: {class_id})")
        print(f"Precision: {box.p[i]:.6f}")
        print(f"Recall:    {box.r[i]:.6f}")
        print(f"mAP50:     {box.ap50[i]:.6f}")
        print(f"mAP50-95:  {box.ap[i].mean():.6f}")

    print("=======================================")
    # Ensure queued CUDA work has completed before recording elapsed time
    # and peak allocated memory.
    if cuda_device is not None:
        torch.cuda.synchronize(cuda_device)

    total_time = time.time() - start_time

    if cuda_device is not None:
        peak_vram = (
            torch.cuda.max_memory_allocated(cuda_device) / (1024 ** 2)
        )
    else:
        peak_vram = 0.0

    metrics = {
        "model": "YOLO11m_original_COCO_pretrained",
        "evaluation_split": "GMOT validation",
        "evaluated_classes": {
            str(coco_id): model.names[coco_id]
            for coco_id in COCO_CLASSES
        },
        "confidence": CONFIDENCE,
        "iou": IOU,
        "max_det": MAX_DET,
        "batch_size": BATCH_SIZE,
        "image_size": IMAGE_SIZE,
        "device": str(device),
        "detection_metrics": {
            "precision": round(
                float(results.results_dict["metrics/precision(B)"]), 6
            ),
            "recall": round(
                float(results.results_dict["metrics/recall(B)"]), 6
            ),
            "mAP50": round(
                float(results.results_dict["metrics/mAP50(B)"]), 6
            ),
            "mAP50-95": round(
                float(results.results_dict["metrics/mAP50-95(B)"]), 6
            ),
        },
        "real_time_metrics": {
            "inference_ms": round(float(results.speed["inference"]), 2),
            "peak_vram_mb": round(float(peak_vram), 2),
        },
        "total_validation_time_sec": round(total_time, 2),
    }

    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

    with open(RESULTS_FILE, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=4)

    print("\n========== CORRECTED COCO RESULTS ==========")
    print(json.dumps(metrics, indent=4))
    print(f"\nResults saved to: {RESULTS_FILE}")


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":
    # Print CUDA status before starting the evaluation.
    DEVICE = check_cuda()

    print("Loading original COCO-pretrained YOLO11m...")
    # If yolo11m.pt is absent, Ultralytics downloads the official weights.
    model = YOLO(str(WEIGHTS))

    check_inputs()
    check_coco_classes(model)

    image_count, class_counts, ignored_counts = (
        create_coco_validation_dataset(model)
    )

    create_yaml(model)
    print("\nChecking generated YAML file:")
    print("YAML path:", DATA_YAML)
    print("File exists:", DATA_YAML.exists())

    with open(DATA_YAML, "r", encoding="utf-8") as f:
        print(f.read())

    evaluate(model, DEVICE)
    evaluate(model, DEVICE)

    print("\nEvaluation completed.")
    print("Original GMOT dataset was not modified.")
    print("Only the GMOT validation split was used.")
