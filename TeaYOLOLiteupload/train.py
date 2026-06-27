import argparse
from ultralytics import YOLO

from models.teayolo_lite_patch import register_teayolo_lite_modules


def parse_args():
    parser = argparse.ArgumentParser(description="Train TeaYOLO-Lite.")

    parser.add_argument(
        "--model",
        type=str,
        default="configs/yolo11n_teayolo_lite.yaml",
        help="Path to model yaml file."
    )

    parser.add_argument(
        "--weights",
        type=str,
        default="yolo11n.pt",
        help="Path to pretrained YOLOv11n weights."
    )

    parser.add_argument(
        "--data",
        type=str,
        default="configs/tea_dataset.yaml",
        help="Path to dataset yaml file."
    )

    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--device", type=str, default="0")
    parser.add_argument("--name", type=str, default="TeaYOLO-Lite")
    parser.add_argument("--cache", action="store_true", help="Use cache during training.")

    return parser.parse_args()


def main():
    args = parse_args()

    # Important: register custom modules before creating YOLO model
    register_teayolo_lite_modules()

    model = YOLO(args.model)

    if args.weights:
        model.load(args.weights)

    print("\n--- TeaYOLO-Lite model information ---\n")
    model.info(detailed=False)

    model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        cache=args.cache,
        workers=args.workers,
        name=args.name,
        device=args.device,
        close_mosaic=10,
    )


if __name__ == "__main__":
    main()
