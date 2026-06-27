import argparse
from ultralytics import YOLO

from models.teayolo_lite_patch import register_teayolo_lite_modules


def parse_args():
    parser = argparse.ArgumentParser(description="Validate TeaYOLO-Lite.")

    parser.add_argument(
        "--weights",
        type=str,
        required=True,
        help="Path to trained TeaYOLO-Lite weights."
    )

    parser.add_argument(
        "--data",
        type=str,
        default="configs/tea_dataset.yaml",
        help="Path to dataset yaml file."
    )

    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--device", type=str, default="0")
    parser.add_argument("--split", type=str, default="test", choices=["train", "val", "test"])

    return parser.parse_args()


def main():
    args = parse_args()

    # Important: register custom modules before loading checkpoint
    register_teayolo_lite_modules()

    model = YOLO(args.weights)

    metrics = model.val(
        data=args.data,
        split=args.split,
        imgsz=args.imgsz,
        batch=args.batch,
        workers=args.workers,
        device=args.device,
        plots=True,
    )

    print("\n================ Validation Results ================\n")
    print(f"Precision: {metrics.box.mp:.4f}")
    print(f"Recall:    {metrics.box.mr:.4f}")
    print(f"mAP@50:    {metrics.box.map50:.4f}")
    print(f"mAP@50-95: {metrics.box.map:.4f}")


if __name__ == "__main__":
    main()
