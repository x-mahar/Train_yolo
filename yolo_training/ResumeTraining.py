import argparse
import os
import torch
import yaml
from pathlib import Path
from urllib.request import urlretrieve

from ultralytics import YOLO
from ultralytics.utils import LOGGER


def parse_args():
    parser = argparse.ArgumentParser(description='YOLOv11 Shape Detection Training')
    parser.add_argument('--data', type=str, default='./yolo_training/shapes.yaml', help='Dataset config path')
    parser.add_argument('--weights', type=str, default='yolo11s.pt', help='Initial weights path')
    parser.add_argument('--epochs', type=int, default=50, help='Total training epochs (default=50)')
    parser.add_argument('--batch-size', type=int, default=32, help='Batch size')
    parser.add_argument('--img-size', type=int, default=640, help='Train/val image size')
    parser.add_argument('--device', default='0', help='CUDA device(s), use "cpu" for CPU only')
    parser.add_argument('--name', default='shapes_v11', help='Training run name')
    parser.add_argument('--resume', action='store_true', help='Resume training from last.pt')
    return parser.parse_args()


def verify_dataset(data_path):
    """Validate dataset config and folder structure"""
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Dataset YAML not found: {data_path}")
    with open(data_path) as f:
        data = yaml.safe_load(f)
    required_keys = ['train', 'val', 'nc', 'names']
    missing = [k for k in required_keys if k not in data]
    if missing:
        raise KeyError(f"Missing keys in {data_path}: {missing}")
    LOGGER.info(f"\nDataset: {data_path}")
    LOGGER.info(f"Classes: {data['nc']} ({', '.join(data['names'])})")


def download_weights(weights_path):
    """Download pretrained YOLOv11 weights if missing"""
    if not os.path.exists(weights_path):
        url = 'https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11s.pt'
        LOGGER.info(f'Downloading weights: {url}')
        urlretrieve(url, weights_path)
        LOGGER.info(f'Downloaded weights to {weights_path}')


def main():
    args = parse_args()
    os.environ['CUDA_VISIBLE_DEVICES'] = args.device
    device = torch.device('cuda' if torch.cuda.is_available() and args.device != "cpu" else 'cpu')

    # ===== Verify dataset =====
    verify_dataset(args.data)

    # ===== Handle weights =====
    if args.resume:
        args.weights = f'runs/detect/{args.name}/weights/last.pt'
        if not os.path.exists(args.weights):
            raise FileNotFoundError(f"No last.pt found at {args.weights} to resume training")
        LOGGER.info("Resuming training...")
    else:
        download_weights(args.weights)

    # ===== Model setup =====
    model = YOLO(args.weights)

    # ===== Training =====
    model.train(
        data=args.data,
        epochs=args.epochs,       # default is 50 unless overridden
        batch=args.batch_size,
        imgsz=args.img_size,
        device=device,
        name=args.name,
        resume=args.resume,
        optimizer="AdamW",
        label_smoothing=0.1,
        augment=True
    )

    # ===== Final output =====
    final_dir = Path(f'runs/detect/{args.name}')
    LOGGER.info(f"\nTraining complete. Results saved to {final_dir}")
    LOGGER.info(f"  • Best model: {final_dir}/weights/best.pt")
    LOGGER.info(f"  • Last model: {final_dir}/weights/last.pt")


if __name__ == '__main__':
    main()
