"""Compare anchor-slot collisions for saved VisDrone anchor configurations.

Run from the project directory. Put data_loader.py's demo under a main guard.
No network forward pass or GPU is needed. The loader is read once for both methods.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from tqdm import tqdm

CLASS_NAMES = ('pedestrian', 'people', 'bicycle', 'car', 'van', 'truck',
               'tricycle', 'awning-tricycle', 'bus', 'motor')
SIZE_NAMES = ('<4 px', '4–<8 px', '8–<16 px', '16–<32 px', '>=32 px')


def load_config(path, size):
    with path.open(encoding='utf-8') as f:
        config = json.load(f)

    strides = config['strides']

    if strides not in ([8, 16, 32], [4, 8, 16, 32]):
        raise ValueError(f'Unsupported head layout: {path}')

    if (
        config['input_size'] != size or
        config['grid_sizes'] != [size // s for s in strides]
    ):
        raise ValueError(f'Incompatible resolution: {path}')

    anchors = np.asarray(
        config['scaled_anchors'], dtype=np.float32
    )

    if (
        anchors.shape != (3 * len(strides), 2) or
        not np.isfinite(anchors).all() or
        (anchors <= 0).any()
    ):
        raise ValueError(f'Invalid anchors: {path}')

    if not np.allclose(
        anchors * np.repeat(strides, 3)[:, None],
        config['pixel_anchors']
    ):
        raise ValueError(f'Pixel and grid anchors disagree: {path}')

    return config, anchors


def assign_slots(boxes, anchors, grid_sizes, input_size):
    """Replicate generate_yolo_targets_global's first-best, first-wins policy.

    boxes: [N,4] resized xyxy pixels, in original annotation order.
    anchors: [9,2] in grid units. Returns best anchor, collision mask, best IoU.
    Uses the target generator's grid-space IoU and 1e-6 denominator epsilon.
    """
    boxes = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
    wh = (boxes[:, 2:] - boxes[:, :2]) / input_size
    centers = ((boxes[:, :2] + boxes[:, 2:]) / 2) / input_size
    ious = []
    for i, S in enumerate(grid_sizes):
        dims = wh * S
        a = anchors[i * 3:(i + 1) * 3]
        inter = np.minimum(dims[:, None, :], a[None, :, :]).prod(axis=2)
        union = dims.prod(axis=1)[:, None] + a.prod(axis=1)[None, :] - inter
        ious.append(inter / (union + 1e-6))
    ious = np.concatenate(ious, axis=1)
    best = ious.argmax(axis=1)  # first anchor wins ties, as in Python max
    best_iou = ious[np.arange(len(boxes)), best]
    collision = np.zeros(len(boxes), dtype=bool)
    occupied = set()  # reset for every image and every anchor configuration
    for j, a in enumerate(best):
        S = grid_sizes[a // 3]
        x, y = np.clip((centers[j] * S).astype(int), 0, S - 1)
        key = (int(a), int(y), int(x))  # global anchor index includes scale
        if key in occupied:
            collision[j] = True
        else:
            occupied.add(key)
    return best, collision, best_iou


def rate(lost, total):
    return 100 * lost / total if total else None


def row(name, total, lost):
    total, lost = int(total), int(lost)
    return dict(group=name, attempted=total, assigned=total-lost,
                collisions=lost, collision_pct=rate(lost, total))


class Results:
    def __init__(self, strides):
        self.heads = tuple(
            f'P{s.bit_length() - 1}' for s in strides
        )

        self.head = np.zeros(
            (len(self.heads), 2), dtype=np.int64
        )

        self.size = np.zeros((5, 2), dtype=np.int64)
        self.cls = np.zeros((10, 2), dtype=np.int64)

        self.head_size = np.zeros(
            (len(self.heads), 5, 2), dtype=np.int64
        )

        self.images = []
        self.sub8_coarse = 0
        self.sub8_total = 0

        self.sub8_per_head = np.zeros(
            len(self.heads), dtype=np.int64
        )

    def add(self, image_id, boxes, labels, best, collision):
        heads = best // 3
        min_side = (boxes[:, 2:] - boxes[:, :2]).min(axis=1)
        sizes = np.searchsorted([4, 8, 16, 32], min_side, side='right')
        for table, index in ((self.head, heads), (self.size, sizes), (self.cls, labels)):
            np.add.at(table[:, 0], index, 1)
            np.add.at(table[:, 1], index, collision.astype(np.int64))
        np.add.at(self.head_size[:, :, 0], (heads, sizes), 1)
        np.add.at(self.head_size[:, :, 1], (heads, sizes), collision.astype(np.int64))
        self.sub8_coarse += int(((min_side < 8) & (heads > 0)).sum())
        self.sub8_total += int((min_side < 8).sum())
        np.add.at(
            self.sub8_per_head,
            heads[min_side < 8],
            1
        )
        item = row(str(image_id), len(boxes), collision.sum())
        item['image_id'] = item.pop('group')
        for i, name in enumerate(self.heads):
            item[name + '_attempted'] = int((heads == i).sum())
            item[name + '_collisions'] = int(((heads == i) & collision).sum())
        self.images.append(item)

    def summary(self):
        total, lost = self.head.sum(axis=0)
        return {'overall': row('all', total, lost),
                'per_head': [
                    row(n, *v) for n, v in zip(self.heads, self.head)
                ],
                'per_size': [row(n, *v) for n, v in zip(SIZE_NAMES, self.size)],
                'per_class': [row(n, *v) for n, v in zip(CLASS_NAMES, self.cls)],
                'per_head_and_size': [
                    row(f'{h} / {s}', *self.head_size[i, j])
                    for i, h in enumerate(self.heads)
                    for j, s in enumerate(SIZE_NAMES)
                ],
                'images_with_collisions': sum(x['collisions'] > 0 for x in self.images),
                'sub8_routed_above_finest_head': self.sub8_coarse,
                'sub8_total': self.sub8_total,
                'sub8_coarse_pct': rate(self.sub8_coarse, self.sub8_total),
                'sub8_distribution_pct': {
                    name: rate(count, self.sub8_total)
                    for name, count in zip(
                    self.heads, self.sub8_per_head
                    )
                },
            }


def write_csv(path, rows):
    if rows:
        with path.open('w', newline='', encoding='utf-8-sig') as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def print_rows(rows):
    print(f'{"Group":25s} {"Attempted":>11s} {"Assigned":>11s} {"Lost":>10s} {"Lost %":>9s}')
    for r in rows:
        pct = 'n/a' if r['collision_pct'] is None else f'{r["collision_pct"]:.2f}%'
        print(f'{r["group"]:25s} {r["attempted"]:11,d} {r["assigned"]:11,d} {r["collisions"]:10,d} {pct:>9s}')


def plot_comparison(summaries, output, show):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 5))
    names = list(summaries)
    head_names = [
        r['group']
        for r in next(iter(summaries.values()))['per_head']
    ]

    x = np.arange(1 + len(head_names))
    width = .8 / len(names)
    for i, name in enumerate(names):
        s = summaries[name]
        rows = [s['overall']] + s['per_head']
        values = [r['collision_pct'] if r['collision_pct'] is not None else np.nan for r in rows]
        bars = ax.bar(x + (i-(len(names)-1)/2)*width, values, width, label=name)
        ax.bar_label(bars, fmt='%.2f%%', padding=3)
    ax.set_xticks(x, ['Overall', *head_names])
    ax.set_ylabel('GT objects lost to slot collisions (%)')
    ax.set_title('Anchor assignment collision rates (before augmentation)')
    ax.legend()
    ax.margins(y=.18)
    fig.tight_layout()
    fig.savefig(output / 'collision_comparison.png', dpi=160)
    if show:
        plt.show()
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--image-dir', default='VisDrone2019-DET-train/images')
    parser.add_argument('--annotation-dir', default='VisDrone2019-DET-train/annotations')
    parser.add_argument('--input-size', type=int, default=608)
    parser.add_argument('--anchor-dir', type=Path, default=Path('anchor_results'))
    parser.add_argument('--method', choices=['both', 'euclidean', 'iou'], default='both')
    parser.add_argument('--subset-size', type=int)
    parser.add_argument('--top', type=int, default=10)
    parser.add_argument('--show', action='store_true')
    parser.add_argument('--p2', action='store_true')
    args = parser.parse_args()
    if args.input_size <= 0 or args.input_size % 32 or (args.subset_size is not None and args.subset_size <= 0) or args.top < 0:
        parser.error('Use a positive multiple of 32, a positive subset size and nonnegative --top.')
    methods = ('euclidean', 'iou') if args.method == 'both' else (args.method,)
    suffix = '_p2' if args.p2 else ''
    configs = {
        m: load_config(
            args.anchor_dir /
            f'{args.input_size}_{m}{suffix}' /
            'anchors.json',
            args.input_size
        )
        for m in methods
    }
    from data_loader import VisDrone_Dataset
    dataset = VisDrone_Dataset(input_size=args.input_size, image_dir=args.image_dir,
                               annotation_dir=args.annotation_dir, augment=False,
                               transform=None, subset_size=args.subset_size)
    results = {
        m: Results(config['strides'])
        for m, (config, anchors) in configs.items()
    }
    skipped = 0
    for idx in tqdm(range(len(dataset)), desc='Analyzing anchor assignments'):
        _, boxes, labels, _, image_id = dataset[idx]
        boxes = boxes.cpu().numpy().astype(np.float32, copy=False)
        labels = labels.cpu().numpy().astype(np.int64, copy=False)
        valid = np.isfinite(boxes).all(axis=1) & ((boxes[:, 2:] - boxes[:, :2]) > 0).all(axis=1) & (labels >= 0) & (labels < 10)
        skipped += int((~valid).sum())
        boxes, labels = boxes[valid], labels[valid]
        for m, (config, anchors) in configs.items():
            best, collision, _ = assign_slots(boxes, anchors, config['grid_sizes'], args.input_size)
            results[m].add(image_id, boxes, labels, best, collision)
    output = args.anchor_dir / (
        f'{args.input_size}_assignment_analysis{suffix}'
    )
    if args.subset_size is not None:
        output /= f'subset_{args.subset_size}'
    output.mkdir(parents=True, exist_ok=True)
    summaries = {}
    for m, result in results.items():
        s = result.summary()
        summaries[m] = s
        print(f'\n=== {m.upper()} ===')
        print_rows([s['overall']] + s['per_head'])
        print('\nBy minimum box dimension:')
        print_rows(s['per_size'])
        print('\nBy class:')
        print_rows(s['per_class'])
        print(f'Images with collisions: {s["images_with_collisions"]:,}/{len(dataset):,}')
        print('\nSub-8 px objects by detection head:')
        for head, pct in s['sub8_distribution_pct'].items():
            print(f'  {head}: {pct:.4f}%' if pct is not None
                else f'  {head}: n/a')
        worst = sorted(result.images, key=lambda x: (x['collisions'], x['collision_pct'] or 0), reverse=True)
        print(f'\nTop {args.top} images by number of lost objects:')
        for item in worst[:args.top]:
            print(f'  {item["image_id"]}: {item["collisions"]}/{item["attempted"]} lost ({item["collision_pct"] or 0:.2f}%)')
        write_csv(output / f'{m}_per_image.csv', worst)
        write_csv(output / f'{m}_per_head_and_size.csv', s['per_head_and_size'])
    if len(methods) == 2:
        print('\n=== COMPARISON ===')
        print_rows([dict(s['overall'], group=m) for m, s in summaries.items()])
    payload = {'input_size': args.input_size, 'num_images': len(dataset), 'subset_size': args.subset_size,
               'skipped_invalid_boxes': skipped, 'policy': 'global best shape IoU; first annotation wins occupied slot; no fallback',
               'augmentation': False, 'results': summaries}
    suffix = '' if args.method == 'both' else '_' + args.method
    with (output / f'assignment_summary{suffix}.json').open('w', encoding='utf-8') as f:
        json.dump(payload, f, indent=2)
    if args.method == 'both':
        plot_comparison(summaries, output, args.show)
    print(f'\nSaved analysis to {output.resolve()}')


if __name__ == '__main__':
    main()
