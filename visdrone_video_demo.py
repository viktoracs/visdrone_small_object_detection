# Frame-by-frame inference with the custom VisDrone YOLOv3/ResNet50 model
# Run from the project directory containing YOLO_VisDrone_ResNet50_model.py and evaluate.py
# Source can be a VisDrone frame directory or a video file
# Example command: python visdrone_video_demo.py --checkpoint runs/K_608_p2_crop_aug_100/best_map.pth --source "VisDrone2019-VID-val/sequences/uav0000305_00000_v/" --output visdrone_intersection_demo.mp4 --conf 0.5 --nms 0.5 --show
# The playback FPS and inference FPS are independent

import argparse
import re
import time
from pathlib import Path

import cv2
import torch
from torchvision import transforms
from tqdm import tqdm

from evaluate import CLASS_NAMES, NUM_CLASSES
from YOLO_VisDrone_ResNet50_model import YOLOv3


def natural_key(path):
    return [int(s) if s.isdigit() else s.lower()
            for s in re.split(r'(\d+)', path.name)]


def directory_frames(paths):
    for path in paths:
        frame = cv2.imread(str(path))
        if frame is None:
            raise RuntimeError(f'Cannot read {path}')
        yield frame


def video_frames(cap):
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        yield frame


def sync(device):
    if device.type == 'cuda':
        torch.cuda.synchronize(device)


@torch.inference_mode()
def detect(model, frame, config, transform, device, args):
    h, w = frame.shape[:2]
    size = config['input_size']
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    rgb = cv2.resize(rgb, (size, size), interpolation=cv2.INTER_LINEAR)
    image = transform(rgb).unsqueeze(0).to(device)
    outputs = model(image)
    # Same decoder as evaluate.py: coordinates are already original pixels.
    pred = model.decode_predictions(
        outputs, config['scaled_anchors'], w, h,
        num_classes=NUM_CLASSES, conf_threshold=args.conf,
        nms_threshold=args.nms
    )[0]
    boxes = pred['boxes']
    valid = (torch.isfinite(boxes).all(dim=1)
             & torch.isfinite(pred['scores'])
             & (boxes[:, 2:] > boxes[:, :2]).all(dim=1)
             & (pred['labels'] >= 0) & (pred['labels'] < NUM_CLASSES))
    pred = {k: v[valid] for k, v in pred.items()}
    keep = pred['scores'].argsort(descending=True)[:args.max_det]
    return {k: v[keep].detach().cpu() for k, v in pred.items()}


COLORS = [(255, 170, 0), (0, 170, 255), (0, 210, 0), (0, 0, 255),
          (180, 90, 180), (255, 100, 100), (100, 180, 255),
          (190, 100, 230), (0, 220, 220), (220, 220, 0)]


def draw(frame, pred, fps):
    h, w = frame.shape[:2]
    for box, score, label in zip(pred['boxes'], pred['scores'], pred['labels']):
        x1, y1, x2, y2 = box.round().int().tolist()
        x1, x2 = max(0, x1), min(w - 1, x2)
        y1, y2 = max(0, y1), min(h - 1, y2)
        if x2 <= x1 or y2 <= y1:
            continue
        label = int(label)
        color = COLORS[label]
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 1)
        caption = f'{CLASS_NAMES[label]} {float(score):.2f}'
        cv2.putText(frame, caption, (x1, max(12, y1 - 3)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1, cv2.LINE_AA)
    cv2.putText(frame, f'Detections: {len(pred["boxes"])} | Pipeline: {fps:.1f} FPS',
                (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2,
                cv2.LINE_AA)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--source', required=True, help='Frame folder or video file')
    p.add_argument('--output', default='visdrone_demo.mp4')
    p.add_argument('--conf', type=float, default=0.5)
    p.add_argument('--nms', type=float, default=0.5)
    p.add_argument('--max-det', type=int, default=500)
    p.add_argument('--fps', type=float, help='Output playback FPS; frame folders default to 30')
    p.add_argument('--show', action='store_true', help='Display preview; press q to stop')
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = p.parse_args()
    if not (0 <= args.conf <= 1 and 0 <= args.nms <= 1 and args.max_det > 0):
        p.error('Thresholds must be in [0,1] and max-det must be positive')
    if args.fps is not None and not args.fps > 0:
        p.error('FPS must be positive')

    source, output = Path(args.source), Path(args.output)
    if not source.exists():
        p.error(f'Source not found: {source}')
    if source.resolve() == output.resolve() or output.exists():
        p.error('Choose a new output file (will not overwrite existing files)')

    device = torch.device(args.device)
    checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    config = checkpoint['config']
    # Match the checkpoint-loading code in your existing evaluate.py.
    model = YOLOv3(NUM_CLASSES, config['scaled_anchors'])
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device).eval()
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    cap = writer = None
    count, elapsed, timed = 0, 0.0, 0
    warmup = 5
    output.parent.mkdir(parents=True, exist_ok=True)
    try:
        if source.is_dir():
            paths = sorted((f for f in source.iterdir()
                            if f.suffix.lower() in {'.jpg', '.jpeg', '.png'}),
                           key=natural_key)
            if not paths:
                raise RuntimeError(f'No image frames in {source}')
            frames, total = directory_frames(paths), len(paths)
            playback_fps = args.fps or 30.0
        else:
            cap = cv2.VideoCapture(str(source))
            if not cap.isOpened():
                raise RuntimeError(f'Cannot open video {source}')
            frames = video_frames(cap)
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or None
            source_fps = cap.get(cv2.CAP_PROP_FPS)
            playback_fps = args.fps or (source_fps if source_fps > 0 else 30.0)

        for frame in tqdm(frames, total=total, desc='Detect'):
            h, w = frame.shape[:2]
            if writer is None:
                resolution = (w, h)
                writer = cv2.VideoWriter(str(output), cv2.VideoWriter_fourcc(*'mp4v'),
                                         playback_fps, resolution)
                if not writer.isOpened():
                    raise RuntimeError(f'Cannot create {output}')
            if (w, h) != resolution:
                raise RuntimeError('Frame resolution changed within the sequence')

            sync(device)
            start = time.perf_counter()
            pred = detect(model, frame, config, transform, device, args)
            sync(device)
            dt = time.perf_counter() - start
            count += 1
            if count > warmup:
                elapsed += dt
                timed += 1
            draw(frame, pred, timed / elapsed if timed else 1 / dt)
            writer.write(frame)
            if args.show:
                cv2.imshow('VisDrone detections', frame)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
    finally:
        if writer is not None:
            writer.release()
        if cap is not None:
            cap.release()
        if args.show:
            cv2.destroyAllWindows()

    if not count:
        raise RuntimeError('No frames processed')
    print(f'Saved {count} frames to {output} at {playback_fps:.2f} playback FPS')
    if timed:
        print(f'{timed / elapsed:.2f} inference pipeline FPS | {1000 * elapsed / timed:.2f} ms/frame')
        print('Includes preprocessing, model, decoding/NMS and CPU transfer; '
              'excludes first 5 frames, video I/O, drawing and display.')


if __name__ == '__main__':
    main()
