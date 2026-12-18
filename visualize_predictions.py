# Compare VisDrone ground truth and exported detections without inference

# Run evaluate.py for getting the .txt files, e.g.:
# python evaluate.py --checkpoint runs/A1_608_iou_aug/best_map.pth --output runs/A1_608_iou_aug/eval_best_map
# Then:
# python visualize_predictions.py --predictions runs/A1_608_iou_aug/eval_best_map/predictions --conf 0.1

import argparse
from pathlib import Path
import random

import cv2
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

CLASSES = ['pedestrian', 'people', 'bicycle', 'car', 'van', 'truck',
           'tricycle', 'awning-tricycle', 'bus', 'motor']
COLORS = plt.get_cmap('tab10').colors


def read_boxes(path, prediction=False, conf=0.25):
    boxes = []
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        x, y, w, h, score, category, *_ = map(float, line.strip().rstrip(',').split(','))
        category = int(category)
        if w <= 0 or h <= 0 or not 1 <= category <= 10:
            continue
        if (prediction and score < conf) or (not prediction and score == 0):
            continue
        boxes.append((x, y, w, h, score, category))
    return boxes


def draw(ax, image, boxes, title, prediction=False, labels=True):
    ax.imshow(image)
    H, W = image.shape[:2]
    for x, y, w, h, score, category in boxes:
        x1, y1 = max(0, x), max(0, y)
        x2, y2 = min(W, x+w), min(H, y+h)
        if x2 <= x1 or y2 <= y1:
            continue
        color = COLORS[category-1]
        ax.add_patch(Rectangle((x1, y1), x2-x1, y2-y1,
                               fill=False, edgecolor=color, linewidth=1.1))
        if labels:
            text = CLASSES[category-1]
            if prediction:
                text += f' {score:.2f}'
            ax.text(x1, y1, text, fontsize=6, color='white', va='bottom',
                    clip_on=True, bbox=dict(facecolor=color, alpha=.8, pad=1, edgecolor='none'))
    ax.set_title(f'{title} ({len(boxes)} boxes)')
    ax.axis('off')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=Path('VisDrone2019-DET-val'))
    p.add_argument('--predictions', type=Path, default=Path('runs/A1_608_iou_aug/validation_predictions/predictions'))
    p.add_argument('--image-id', '--fixed-image-id', dest='image_id')
    p.add_argument('--num-images', type=int, default=5)
    p.add_argument('--conf', type=float, default=0.25)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--no-labels', action='store_true')
    p.add_argument('--output', type=Path, help='Save PNG comparisons in this directory')
    p.add_argument('--no-show', action='store_true')
    args = p.parse_args()
    if not 0 <= args.conf <= 1 or args.num_images < 1:
        p.error('Confidence must be in [0,1] and num-images must be positive.')
    if args.no_show and args.output is None:
        p.error('--no-show requires --output')
    if not args.predictions.is_dir():
        p.error(f'Prediction directory not found: {args.predictions}')
    paths = sorted((args.root / 'images').glob('*.jpg'))
    if args.image_id:
        paths = [x for x in paths if x.stem == Path(args.image_id).stem]
    else:
        paths = [x for x in paths if (args.predictions / f'{x.stem}.txt').is_file()]
        paths = random.Random(args.seed).sample(paths, min(args.num_images, len(paths)))
    if not paths:
        p.error('No matching images with exported predictions found.')
    if args.output:
        args.output.mkdir(parents=True, exist_ok=True)
    for path in paths:
        gt_path = args.root / 'annotations' / f'{path.stem}.txt'
        pred_path = args.predictions / f'{path.stem}.txt'
        if not gt_path.is_file() or not pred_path.is_file():
            p.error(f'Missing annotation or prediction file for {path.stem}')
        image = cv2.imread(str(path))
        if image is None:
            raise RuntimeError(f'Cannot read {path}')
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        gt = read_boxes(gt_path)
        pred = read_boxes(pred_path, prediction=True, conf=args.conf)
        fig, axes = plt.subplots(1, 2, figsize=(18, 8), layout='tight')
        draw(axes[0], image, gt, 'Ground truth', labels=not args.no_labels)
        draw(axes[1], image, pred, f'Predictions, conf >= {args.conf:g}', True, not args.no_labels)
        fig.suptitle(path.stem)
        print(f'{path.stem}: GT={len(gt)}, predictions={len(pred)}')
        if args.output:
            fig.savefig(args.output / f'{path.stem}.png', dpi=160, bbox_inches='tight')
        if not args.no_show:
            plt.show()
        plt.close(fig)


if __name__ == '__main__':
    main()
