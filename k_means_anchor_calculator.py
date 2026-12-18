import argparse
import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from sklearn.cluster import KMeans
from tqdm import tqdm

# Calculate VisDrone anchors in resized-image pixels using Euclidean K-means
# Run from the project directory
# Stats:
# K-means clustering is less effective, try IoU based clustering () - 75% of the positive anchors assignments go to P3 (small-scale)
# Mean best-anchor IoU0.6054 / Median best-anchor IoU0.6204 (due to Euclidean distance)
# Cars and pedestrians together represent 65.33% of the objects (class imbalance)

CLASS_NAMES = ('pedestrian', 'people', 'bicycle', 'car', 'van', 'truck',
               'tricycle', 'awning-tricycle', 'bus', 'motor')
STRIDES = (8, 16, 32)
NUM_CLUSTERS = 9

# Uses the data_loader's filtering, clipping and resizing (do not resize again)
def collect_boxes(dataset):
    all_wh, all_labels, counts = [], [], []
    for idx in tqdm(range(len(dataset)), desc='Collecting bounding boxes'):
        _, boxes, labels, _, _ = dataset[idx]
        wh = (boxes[:, 2:4] - boxes[:, :2]).cpu().numpy()
        labels = labels.cpu().numpy()
        valid = np.isfinite(wh).all(axis=1) & (wh > 0).all(axis=1)
        wh, labels = wh[valid], labels[valid]
        counts.append(len(wh))
        if len(wh):
            all_wh.append(wh)
            all_labels.append(labels)
    if not all_wh:
        raise ValueError('No valid bounding boxes found.')
    return np.concatenate(all_wh), np.concatenate(all_labels), np.asarray(counts)


def print_statistics(boxes, labels, counts, input_size):
    print(f'\nDataset statistics at {input_size}x{input_size}')
    print(f'Images: {len(counts):,}; valid boxes: {len(boxes):,}')
    print(f'Images without valid targets: {(counts == 0).sum():,}')
    print(f'Objects/image: mean={counts.mean():.2f}, median={np.median(counts):.1f}, max={counts.max()}')
    for name, values in [('Width (px)', boxes[:, 0]), ('Height (px)', boxes[:, 1]),
                         ('Area (px^2)', boxes.prod(axis=1)), ('Aspect ratio (w/h)', boxes[:, 0] / boxes[:, 1])]:
        print(f'{name}: mean={values.mean():.2f}, median={np.median(values):.2f}')
    print('\nClass distribution:')
    for name, count in zip(CLASS_NAMES, np.bincount(labels, minlength=10)):
        print(f'  {name:18s} {count:8,d} ({100 * count / len(boxes):6.2f}%)')
    print('\nObject size versus stride (at least one dimension below threshold):')
    for size in dict.fromkeys((416, input_size)):
        wh = boxes * (size / input_size)
        print(f'  Input {size}x{size}:')
        for threshold in (4, 8, 16, 32):
            mask = (wh < threshold).any(axis=1)
            print(f'    < {threshold:2d} px: {mask.sum():8,d} ({100 * mask.mean():6.2f}%)')


def calculate_anchors(boxes):
    if len(np.unique(boxes, axis=0)) < NUM_CLUSTERS:
        raise ValueError('Need at least nine distinct box shapes for clustering.')
    model = KMeans(n_clusters=NUM_CLUSTERS, random_state=42, n_init=10)
    anchors = model.fit(boxes).cluster_centers_
    return anchors[np.argsort(anchors.prod(axis=1))]


# Pairwise shape IoU, assuming identical box and anchor centers
def anchor_iou(boxes, anchors):
    intersection = np.minimum(boxes[:, None, :], anchors[None, :, :]).prod(axis=-1)
    union = boxes.prod(axis=1)[:, None] + anchors.prod(axis=1)[None, :] - intersection
    return intersection / np.maximum(union, 1e-12)


def report_coverage(boxes, anchors):
    ious = anchor_iou(boxes, anchors)
    best_indices = ious.argmax(axis=1)
    best_ious = ious.max(axis=1)
    print('\nAnchor coverage (shape IoU, not detector recall):')
    print(f'  Mean best IoU:   {best_ious.mean():.4f}')
    print(f'  Median best IoU: {np.median(best_ious):.4f}')
    for threshold in (0.25, 0.5, 0.75):
        print(f'  IoU >= {threshold:.2f}: {100 * (best_ious >= threshold).mean():.2f}%')
    print('\nExpected best-anchor assignments (before grid collisions):')
    for i, stride in enumerate(STRIDES):
        count = (best_indices // 3 == i).sum()
        print(f'  P{i+3} (stride {stride}): {count:,} ({100 * count / len(boxes):.2f}%)')
    return best_ious


def plot_results(boxes, anchors, best_ious, input_size, output_dir, show=False):
    # Sample only for the scatter plot; fitting and metrics use every valid box.
    rng = np.random.default_rng(42)
    sample = boxes[rng.choice(len(boxes), min(len(boxes), 50000), replace=False)]
    fig, ax = plt.subplots(figsize=(9, 7))
    ax.scatter(sample[:, 0], sample[:, 1], s=3, alpha=0.12, label='GT boxes (sample)')
    for i in range(3):
        group = anchors[i*3:(i+1)*3]
        ax.scatter(group[:, 0], group[:, 1], marker='x', s=130, linewidths=2,
                   label=f'P{i+3} anchors')
    ax.set(xscale='log', yscale='log', xlabel='Width (pixels)', ylabel='Height (pixels)',
           title=f'VisDrone box shapes and anchors ({input_size}x{input_size})')
    ax.legend()
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(output_dir / 'anchor_distribution.png', dpi=160)
    fig2, ax2 = plt.subplots(figsize=(8, 5))
    ax2.hist(best_ious, bins=40, range=(0, 1))
    ax2.axvline(0.5, linestyle='--', label='IoU 0.5')
    ax2.set(xlabel='Best anchor shape IoU', ylabel='Number of boxes', title='Anchor coverage')
    ax2.legend()
    fig2.tight_layout()
    fig2.savefig(output_dir / 'anchor_coverage.png', dpi=160)
    if show:
        plt.show()
    plt.close('all')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--image-dir', default='VisDrone2019-DET-train/images')
    parser.add_argument('--annotation-dir', default='VisDrone2019-DET-train/annotations')
    parser.add_argument('--input-size', type=int, default=608)
    parser.add_argument('--subset-size', type=int, default=None, help='Quick testing only; omit for final anchors')
    parser.add_argument('--output-dir', type=Path, default=Path('anchor_results'))
    parser.add_argument('--show', action='store_true', help='Display plots as well as saving them')
    args = parser.parse_args()
    if args.input_size <= 0 or args.input_size % 32:
        parser.error('--input-size must be a positive multiple of 32')
    if args.subset_size is not None and args.subset_size <= 0:
        parser.error('--subset-size must be positive')
    from data_loader import VisDrone_Dataset
    dataset = VisDrone_Dataset(input_size=args.input_size, image_dir=args.image_dir,
                               annotation_dir=args.annotation_dir, augment=False,
                               transform=None, subset_size=args.subset_size)
    boxes, labels, counts = collect_boxes(dataset)
    print_statistics(boxes, labels, counts, args.input_size)
    anchors = calculate_anchors(boxes)
    scaled_anchors = anchors / np.repeat(STRIDES, 3)[:, None]
    print('\nAnchors (small to large):')
    print('Head     Pixel width/height       Grid width/height')
    for i, (pixel, grid) in enumerate(zip(anchors, scaled_anchors)):
        print(f'P{i//3+3}       ({pixel[0]:7.2f}, {pixel[1]:7.2f})     ({grid[0]:7.3f}, {grid[1]:7.3f})')
    best_ious = report_coverage(boxes, anchors)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    result = {'input_size': args.input_size, 'method': 'euclidean_kmeans',
              'subset_size': args.subset_size, 'num_images': len(dataset), 'num_boxes': len(boxes),
              'strides': list(STRIDES), 'grid_sizes': [args.input_size // s for s in STRIDES],
              'pixel_anchors': anchors.tolist(), 'scaled_anchors': scaled_anchors.tolist(),
              'mean_best_iou': float(best_ious.mean()),
              'coverage_iou_0_5': float((best_ious >= 0.5).mean())}
    with (args.output_dir / 'anchors.json').open('w', encoding='utf-8') as f:
        json.dump(result, f, indent=2)
    plot_results(boxes, anchors, best_ious, args.input_size, args.output_dir, args.show)
    print(f'\nResults saved in {args.output_dir.resolve()}')


if __name__ == '__main__':
    main()
