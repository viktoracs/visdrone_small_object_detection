# VisDrone prediction export and optional local COCO-style diagnostic AP
# Official VisDrone scores require its official evaluation toolkit, not this proxy
# Command: 
# python evaluate.py --checkpoint runs/overfit_test/last.pth --root VisDrone2019-DET-train --fixed-image-id 0000002_00005_d_0000014 --output runs/overfit_test/evaluation --max-det 100
# In general: loss measures how accurately the network learns its assigned targets, whereas mAP measures how accurately the final detections match the annotated objects

import argparse
import json
from pathlib import Path
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from YOLO_VisDrone_ResNet50_model import YOLOv3

CLASS_NAMES = ['pedestrian', 'people', 'bicycle', 'car', 'van', 'truck',
               'tricycle', 'awning-tricycle', 'bus', 'motor']

NUM_CLASSES = len(CLASS_NAMES)               


@torch.inference_mode()
def evaluate(model, loader, config, device, output, conf=0.001, nms=0.5, max_det=500, metrics=True):
    if max_det < 10:
        raise ValueError('max_det must be >= 10')
    output = Path(output)
    results = output / 'predictions'
    results.mkdir(parents=True, exist_ok=True)
    metric = None
    if metrics:
        from torchmetrics.detection.mean_ap import MeanAveragePrecision
        # Diagnostic only: this ignores VisDrone ignored-region annotations.
        metric = MeanAveragePrecision(box_format='xyxy', class_metrics=True,
                                      max_detection_thresholds=[1, 10, max_det],
                                      backend="faster_coco_eval"
                                    )
    model.eval()
    size = config['input_size']
    for images, boxes, labels, sizes, ids in tqdm(loader, desc='Evaluate'):
        # The existing decoder merges batch elements, so enforce batch size one.
        assert len(images) == 1, 'Current decoder requires batch_size=1'
        h, w = sizes[0]
        outputs = model(images.to(device))
        pred = model.decode_predictions(outputs, config['scaled_anchors'], w, h,
                                        num_classes=NUM_CLASSES, conf_threshold=conf,
                                        nms_threshold=nms)[0]
        pred = {k: v.detach().cpu() for k, v in pred.items()}
        b = pred['boxes']
        valid = torch.isfinite(b).all(dim=1) & torch.isfinite(pred['scores']) & (b[:, 2:] > b[:, :2]).all(dim=1)
        pred = {k: v[valid] for k, v in pred.items()}
        keep = pred['scores'].argsort(descending=True)[:max_det]
        pred = {k: v[keep] for k, v in pred.items()}
        # Decoder already returns original-image coordinates: do not rescale again.
        # VisDrone rows: left,top,width,height,score,category,-1,-1.
        with (results / f'{ids[0]}.txt').open('w') as f:
            for box, score, label in zip(pred['boxes'], pred['scores'], pred['labels']):
                x1, y1, x2, y2 = box.tolist()
                f.write(f'{x1:.4f},{y1:.4f},{x2-x1:.4f},{y2-y1:.4f},{score.item():.8f},{label.item()+1},-1,-1\n')
        if metric is not None:
            # Loader GT is resized xyxy; compare in original-image coordinates.
            gt = boxes[0] * boxes[0].new_tensor([w/size, h/size, w/size, h/size])
            metric.update([pred], [{'boxes': gt, 'labels': labels[0]}])
    print(f'VisDrone-format predictions saved to {results}')
    if metric is None:
        return None
    stats = metric.compute()
    serial = {k: v.tolist() for k, v in stats.items()}
    serial['note'] = 'Local COCO-style diagnostic, not official VisDrone AP; ignored regions not handled.'
    serial['max_detections_per_image_export'] = max_det
    serial['confidence_threshold'] = conf
    serial['nms_threshold'] = nms
    (output / 'metrics.json').write_text(json.dumps(serial, indent=2))
    print(f'Local mAP50:95={stats["map"].item():.4f}; AP50={stats["map_50"].item():.4f}; AP75={stats["map_75"].item():.4f}')
    for label, ap in zip(stats['classes'].reshape(-1), stats['map_per_class'].reshape(-1)):
        print(f'{CLASS_NAMES[label.item()]:18s}: {ap.item():.4f}')
    return stats


def main():
    from train import make_dataset, collate
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', default='runs/A_608_iou/last.pth')
    p.add_argument('--root', default='VisDrone2019-DET-val')
    p.add_argument('--output', default='runs/A_608_iou/evaluation')
    p.add_argument('--subset-size', type=int)
    p.add_argument('--fixed-image-id')
    p.add_argument('--conf', type=float, default=0.001)
    p.add_argument('--nms', type=float, default=0.5)
    p.add_argument('--max-det', type=int, default=500)
    p.add_argument('--export-only', action='store_true')
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = p.parse_args()
    device = torch.device(args.device)
    checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    config = checkpoint['config']
    dataset = make_dataset(args.root, config['input_size'], args.subset_size, args.fixed_image_id)
    loader = DataLoader(dataset, batch_size=1, shuffle=False, collate_fn=collate)
    expected = {path.stem for path in dataset.image_paths}
    stale = {path.stem for path in (Path(args.output) / 'predictions').glob('*.txt')} - expected
    if stale:
        p.error('Output contains predictions for other images; choose a new --output directory.')
    model = YOLOv3(NUM_CLASSES, config['scaled_anchors'])
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device)
    evaluate(model, loader, config, device, args.output, args.conf, args.nms, args.max_det, not args.export_only)


if __name__ == '__main__':
    main()
