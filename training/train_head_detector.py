"""Fine-tune the two-class YOLO26n Head/Person detector on aligned labels."""
import argparse
from pathlib import Path

import torch
from ultralytics import YOLO


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path(".codex-build/openimages_head_person_v1/dataset.yaml"))
    parser.add_argument("--model", type=Path, default=Path("models/yolo26n-head-person.pt"))
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--optimizer", choices=("auto", "AdamW", "SGD"), default="auto")
    parser.add_argument("--lr0", type=float, default=0.001,
                        help="Initial learning rate; auto optimizer may choose its own value.")
    parser.add_argument("--scale", type=float, default=0.5,
                        help="Ultralytics RandomPerspective scale range; larger values add stronger zoom/crop variation.")
    parser.add_argument("--mosaic", type=float, default=1.0,
                        help="Mosaic probability in [0, 1].")
    parser.add_argument("--name", default="yolo26n_head_person_openimages_v1")
    args = parser.parse_args()
    if not args.data.is_file() or not args.model.is_file():
        parser.error("Thiếu dataset YAML hoặc weights khởi tạo.")
    if args.epochs < 1 or args.imgsz < 320 or args.batch < 1 or args.workers < 0:
        parser.error("epochs/batch phải dương; imgsz cần >=320; workers không âm.")
    if not 0 <= args.scale <= 1.5 or not 0 <= args.mosaic <= 1:
        parser.error("scale cần trong [0, 1.5], mosaic trong [0, 1].")

    if args.lr0 <= 0:
        parser.error("lr0 phải lớn hơn 0.")

    torch.set_num_threads(min(12, torch.get_num_threads()))
    model = YOLO(str(args.model))
    model.train(
        data=str(args.data.resolve()),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device="cpu",
        workers=args.workers,
        patience=min(5, args.epochs),
        seed=args.seed,
        deterministic=True,
        optimizer=args.optimizer,
        lr0=args.lr0,
        close_mosaic=min(3, max(1, args.epochs // 3)),
        scale=args.scale,
        mosaic=args.mosaic,
        cache=False,
        project=str(Path(".codex-build/training_runs").resolve()),
        name=args.name,
        exist_ok=False,
        plots=True,
        save=True,
        val=True,
    )


if __name__ == "__main__":
    main()
