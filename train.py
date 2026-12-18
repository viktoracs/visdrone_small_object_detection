import argparse
import csv
import json
from pathlib import Path
import torch
from torch.utils.data import DataLoader
from torchvision import transforms
from tqdm import tqdm
from data_loader import VisDrone_Dataset
from YOLO_VisDrone_ResNet50_model import YOLOv3
from generate_targets import generate_yolo_targets_global
from yolo_loss import yolo_loss
from evaluate import evaluate

# VisDrone YOLOv3 training
# Challenges: very small objects and class imbalance (mostly cars & pedestrians)

"""

Human annotation convetions of the dataset:

Class	    Annotation convention
pedestrian	A person standing or walking
people	    A person in another posture, including sitting or riding a bicycle
bicycle	    The bicycle itself
motor	    The motorcycle itself

Therefore, a cyclist can legitimately have two overlapping bboxes: bicycle + people (legitimate overlapping detections)

Distinctions:

Bicycle + people: legitimate overlapping detections
Bicycle + pedestrian: potentially a human-posture classification error
Two bicycle detections for one bicycle: genuine duplicate detection
Pedestrian + people for the same person: genuine class confusion


"""

# Roadmap:
"""
Experiment	            Resolution	    Anchors	                Heads	    Assignment
A Initial baseline	    608	            IoU	                    P3-P5	    Best only - done
B Anchor comparison	    608	            Euclidean	            P3-P5	    Best only - far better (new baseline)
C Resolution	        416	            IoU(rescaled)	        P3-P5	    Best only - won't do
D Assignment	        608	            Euclidean	            P3-P5	    Collision-aware - didn't really help (anchor assigment collision was not the main bottleneck)
E Architecture	        608	            Euclidean (12 anchors)	P2-P5	    Best only - Local mAP50:95=0.1349; AP50=0.2823; AP75=0.1139 (check further experiments below: F, G)  

____

Experiment A (608, IoU - best anchor only, P3-P5, Classification: Sigmoid + BCE, no augmentations, no global target assignment)

Epochs: 50
Batch size: 4
Accumulation steps: 4
Effective batch size: 16
Initial LR: 0.0001
Warmup: 3 epochs

Conclusion: serious overfitting and missing generalization

Epoch 50 checkpoint:
mAP50:95    5.83%
AP50	    14.29%	
AP75	    3.87%

Experiment A1 = A + augmentations (horizontal flip + photometric)
Augmentation helped (the validation loss diverged less), but there was no breaktrough

Epoch 22 checkpoint:
Local mAP50:95=0.0731; AP50=0.1802; AP75=0.0511
___

Experiment B (608, Euclidean - best anchor only, P3-P5, Classification: Sigmoid + BCE, augmentations, no global target assignment) 

Local mAP50:95=0.1175; AP50=0.2556; AP75=0.0969
pedestrian        : 0.0869
people            : 0.0672
bicycle           : 0.0223
car               : 0.3960
van               : 0.1433
truck             : 0.1082
tricycle          : 0.0611
awning-tricycle   : 0.0200
bus               : 0.1779
motor             : 0.0923

Clearly better, even if the average number of objects competing for prediction slots are considerably higher:

Head	Available slots	IoU GT/image	Euclidean GT/image
P3	    17,328	        16.49	        39.44
P4	    4,332	        19.65	        11.55
P5	    1,083	        16.90	        2.05

Better anchor shape matching does not necessarily mean better detection performance

With K-means Euclidean clustering 74.4% of the object assignments goes to head P3 (small) where more assignable slots are available + P3 has better prediction & spatial capacities (finer grid)
The Euclidean assignment distribution matches the available prediction capacity more closely
Prediction slots (P3-P4-P5): 76.2% - 19.1% - 4,7%
Euclidean assignments: 74.4% - 21.8% - 3.8%
IoU-based assignments: 31.1% - 37.0% - 31.9%  

____

Experiment D = B + collision-aware anchor assignment

Local mAP50:95=0.1173; AP50=0.2546; AP75=0.0953
pedestrian        : 0.0906
people            : 0.0650
bicycle           : 0.0213
car               : 0.3916
van               : 0.1499
truck             : 0.1028
tricycle          : 0.0597
awning-tricycle   : 0.0169
bus               : 0.1825
motor             : 0.0927

It seems like anchor assignment collisions were not a major performance bottleneck 

Spatial feature resolution remains the limiting factor - It needs to be provedy

____

Experiment E (P2 + 12 anchors)

Data analysis:

Dataset statistics at 608x608
Images: 6,471; valid boxes: 343,204
Images without valid targets: 0
Objects/image: mean=53.04, median=42.0, max=902
Width (px): mean=15.31, median=10.15
Height (px): mean=22.89, median=16.92
Area (px^2): mean=567.36, median=170.89
Aspect ratio (w/h): mean=0.72, median=0.59

Class distribution:
  pedestrian           79,337 ( 23.12%)
  people               27,059 (  7.88%)
  bicycle              10,480 (  3.05%)
  car                 144,866 ( 42.21%)
  van                  24,956 (  7.27%)
  truck                12,875 (  3.75%)
  tricycle              4,812 (  1.40%)
  awning-tricycle       3,246 (  0.95%)
  bus                   5,926 (  1.73%)
  motor                29,647 (  8.64%)

Object size versus stride (at least one dimension below threshold):
  Input 416x416:
    <  4 px:  100,445 ( 29.27%)
    <  8 px:  204,715 ( 59.65%)
    < 16 px:  290,945 ( 84.77%)
    < 32 px:  332,832 ( 96.98%)
  Input 608x608:
    <  4 px:   54,625 ( 15.92%)
    <  8 px:  144,517 ( 42.11%)
    < 16 px:  248,646 ( 72.45%)
    < 32 px:  315,630 ( 91.97%)

=== EUCLIDEAN ===

Anchors (small to large):
Head     Pixel width/height       Grid width/height
P3       (   5.07,    8.28)     (  1.269,   2.070)
P3       (   7.31,   18.13)     (  1.828,   4.531)
P3       (  16.78,   14.36)     (  4.196,   3.591)
P4       (  12.60,   30.46)     (  1.575,   3.807)
P4       (  29.36,   24.88)     (  3.670,   3.110)
P4       (  20.52,   47.36)     (  2.565,   5.920)
P5       (  45.65,   38.36)     (  2.853,   2.398)
P5       (  32.13,   70.86)     (  2.008,   4.429)
P5       (  69.66,   58.42)     (  4.354,   3.651)
P6       (  51.16,  109.74)     (  1.599,   3.430)
P6       ( 111.45,   87.65)     (  3.483,   2.739)
P6       (  96.20,  177.30)     (  3.006,   5.541)

Anchor coverage (shape IoU, not detector recall):
  Mean best IoU:   0.6445
  Median best IoU: 0.6614
  IoU >= 0.25: 97.41%
  IoU >= 0.50: 83.63%
  IoU >= 0.75: 24.87%
  Sub-8 px mean best IoU: 0.5645
  Sub-8 px coverage at 0.5: 66.16%

Expected best-anchor assignments (before grid collisions):
  P2 (stride 4): 219,881 (64.07%)
  P3 (stride 8): 87,532 (25.50%)
  P4 (stride 16): 29,744 (8.67%)
  P5 (stride 32): 6,047 (1.76%)


Local mAP50:95=0.1349; AP50=0.2823; AP75=0.1139
pedestrian        : 0.1138
people            : 0.0836
bicycle           : 0.0283
car               : 0.4319
van               : 0.1769
truck             : 0.1079
tricycle          : 0.0653
awning-tricycle   : 0.0258
bus               : 0.2081
motor             : 0.1074

Experiment F = Experiment E + stronger augmentations (50% probability / zoom-in 1-1.5x / translate (x-y) 10% - 60.8 px)

Local mAP50:95=0.1579; AP50=0.3197; AP75=0.1395
pedestrian        : 0.1342
people            : 0.0976
bicycle           : 0.0291
car               : 0.4504
van               : 0.2040
truck             : 0.1630
tricycle          : 0.0873
awning-tricycle   : 0.0430
bus               : 0.2439
motor             : 0.1266

Experiment G = F + global ignore mask

The global ignore mask tells each detection head that objects assigned to other heads also exist
It only removes their negative objectness penalty when the overlap is sufficient (IoU > 0.5), e.g.

P3 prediction	        Same-scale ignore	Global ignore
IoU = 0.7 with P2 GT	Negative	        Ignored
IoU = 0.3 with P2 GT	Negative*	        Negative
No overlap with any GT	Negative	        Negativ

Local mAP50:95=0.1638; AP50=0.3268; AP75=0.1458
pedestrian        : 0.1379
people            : 0.0938
bicycle           : 0.0315
car               : 0.4689
van               : 0.2098
truck             : 0.1699
tricycle          : 0.0895
awning-tricycle   : 0.0434
bus               : 0.2605
motor             : 0.1326

Experiment H = G + CIoU (Complete IoU)

Local mAP50:95=0.1683; AP50=0.3315; AP75=0.1479
pedestrian        : 0.1429
people            : 0.0975
bicycle           : 0.0396
car               : 0.4780
van               : 0.2166
truck             : 0.1735
tricycle          : 0.0922
awning-tricycle   : 0.0356
bus               : 0.2663
motor             : 0.1402

Experiment I = H + class-weighted BCE (moderate inverse-frequency class weighting) Why? Still false classifications based on visualized predictions

Local mAP50:95=0.1684; AP50=0.3345; AP75=0.1476
pedestrian        : 0.1371
people            : 0.0974
bicycle           : 0.0378
car               : 0.4705
van               : 0.2220
truck             : 0.1731
tricycle          : 0.0970
awning-tricycle   : 0.0468
bus               : 0.2731
motor             : 0.1290

So far:

Experiment	Modification	            mAP50:95	Gain (pp)
B	        Euclidean anchors	        11.75%	    +4.43
D	        Collision-aware assignment	11.73%	    -0.02
E	        P2 architecture	            13.49%	    +1.74
F	        Stronger augmentation	    15.79%	    +2.30
G	        Global ignore	            16.38%	    +0.59
H	        CIoU	                    16.83%	    +0.45
I	        Weighted classification	    16.84%	    +0.01

J = H (no class weighting) + original-resolution crop augmentation - original crop (post-resize zoom) replaced (cropping before resizing can preserve more distinguishing features)

Local mAP50:95=0.1723; AP50=0.3385; AP75=0.1518
pedestrian        : 0.1432
people            : 0.1036
bicycle           : 0.0374
car               : 0.4797
van               : 0.2203
truck             : 0.1858
tricycle          : 0.0933
awning-tricycle   : 0.0506
bus               : 0.2651
motor             : 0.1439

K = J for 100 epochs

Local mAP50:95=0.1853; AP50=0.3567; AP75=0.1690
pedestrian        : 0.1586
people            : 0.1131
bicycle           : 0.0454
car               : 0.4958
van               : 0.2302
truck             : 0.1824
tricycle          : 0.1090
awning-tricycle   : 0.0512
bus               : 0.3092
motor             : 0.1577

----

Local mAP:

Local mAP50:95=0.1853; AP50=0.3567; AP75=0.1690
pedestrian        : 0.1586
people            : 0.1131
bicycle           : 0.0454
car               : 0.4958
van               : 0.2302
truck             : 0.1824
tricycle          : 0.1090
awning-tricycle   : 0.0512
bus               : 0.3092
motor             : 0.1577


v-env for the benchmark:
conda create -n visdrone-eval python=3.10 -y
conda activate visdrone-eval

The model was evaluated on the VisDrone2019-DET test-dev dataset using the Python port of the official VisDrone DET evaluation toolkit (tjiiv-cprg/visdrone-det-toolkit-python):
Average Precision  (AP) @[ IoU=0.50:0.95 | maxDets=500 ] = 17.219348907470703%.
Average Precision  (AP) @[ IoU=0.50      | maxDets=500 ] = 34.02923583984375%.
Average Precision  (AP) @[ IoU=0.75      | maxDets=500 ] = 15.786280632019043%.
Average Recall     (AR) @[ IoU=0.50:0.95 | maxDets=  1 ] = 1.2699166536331177%.
Average Recall     (AR) @[ IoU=0.50:0.95 | maxDets= 10 ] = 9.353306770324707%.
Average Recall     (AR) @[ IoU=0.50:0.95 | maxDets=100 ] = 23.318309783935547%.
Average Recall     (AR) @[ IoU=0.50:0.95 | maxDets=500 ] = 27.234952926635742%.
Class 0 AP = 7.82289981842041%
Class 1 AP = 4.512382507324219%
Class 2 AP = 2.4646902084350586%
Class 3 AP = 38.76025390625%
Class 4 AP = 15.480656623840332%
Class 5 AP = 15.957784652709961%
Class 6 AP = 7.7071685791015625%
Class 7 AP = 4.821678161621094%
Class 8 AP = 28.32443618774414%
Class 9 AP = 8.221662521362305%

----

Summary:

Out of curiosity and because I'm also interested in drone technology, I wanted to investigate how my previous YOLOv3-style detector preforms on the VisDrone dataset. Although YOLOv3 is no longer a state-of-the-art architecture, adapting it to small-object detection was a natural next step for me.

The main challenges of this dataset are the large number of small objects in aerial drone imagery and the significant class imbalance, with cars and pedestrians being the dominant categories. 

It turned out that even the smallest detection head (stride 8) struggled with small-object detection. I therefore retained Euclidean K-means anchor clustering, which performed better than IoU-based clustering in my experiments, as well as the ResNet-50 backbone + FPN and introduced the following changes:
Higher input resolution (608x608) to retain more image detail (even at this resolution, 15.92% of the bounding boxes (54,625 objects) have at least one dimension smaller than 4 pixels)
An additional P2 detection head with stride 4 and 3 additional anchor boxes = 12 anchors in total (introducing P2 reduced the percentage of GT objects lost due to target assignment collisions from 7.98% to 2.36%)
Complete IoU (CIoU) loss for bounding box regression (instead of MSE)
Global ignore mask across all detection scales
Stronger geometric augmentations (e.g. original-resolution crop, etc.) to improve generalization and mitigate overfitting
Training for 100 epochs using Adam, cosine LR annealing, a 3-epoch warmup, a peak LR of 1e-4, batch size 4, gradient accumulation 4

The video inference was performed on the VisDrone2019-VID-val sequences with 0.5 confidence, 0.5 NMS and 30 FPS.

Benchmarked on an NVIDIA GeForce RTX 4070 (for now). The detector achieves inference throughput of 57.77 FPS (17.31 ms/frame) at the input resolution of 608x608.

Based on the annotation conventions of the dataset bicycle + people are legitimate overlapping detections.

"""

NUM_CLASSES = 10
STRIDES = [8, 16, 32]

def calculate_class_weights():

    counts = torch.tensor([
        79337,   # pedestrian
        27059,   # people
        10480,   # bicycle
        144866,  # car
        24956,   # van
        12875,   # truck
        4812,    # tricycle
        3246,    # awning-tricycle
        5926,    # bus
        29647    # motor
    ], dtype=torch.float32)

    weights = counts.pow(-0.5)

    # Normalize average class weight to 1
    weights = weights / weights.mean()

    # Limit extreme weighting
    weights = weights.clamp(0.5, 2.0)

    return weights.tolist()

def load_config(path, input_size=None):
    with open(path) as f:
        config = json.load(f)

    source_size = config['input_size']
    size = source_size if input_size is None else input_size

    strides = config['strides']

    if size <= 0 or size % 32:
        raise ValueError("Invalid input size.")

    if strides not in ([8, 16, 32], [4, 8, 16, 32]):
        raise ValueError("Unsupported detection scales.")

    anchors = config['pixel_anchors']

    if len(anchors) != 3 * len(strides) or any(
        len(a) != 2 or
        not all(0 < x < float('inf') for x in a)
        for a in anchors
    ):
        raise ValueError("Invalid anchors.")

    pixels = [
        [float(x) * size / source_size for x in a]
        for a in anchors
    ]

    return dict(
        input_size=size,
        strides=strides,
        grid_sizes=[size // s for s in strides],
        pixel_anchors=pixels,
        scaled_anchors=[
            [x / strides[i // 3] for x in a]
            for i, a in enumerate(pixels)
        ],
        num_classes=NUM_CLASSES,
        method=config.get('method', 'unknown')
    )


def make_dataset(root, size, subset=None, image_id=None, augment=False):
    root = Path(root)
    transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize(
        [0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
    return VisDrone_Dataset(size, root / 'images', root / 'annotations',
                            augment=augment, transform=transform,
                            subset_size=subset, fixed_image_id=image_id)


def collate(batch):
    images, boxes, labels, sizes, ids = zip(*batch)
    return torch.stack(images), list(boxes), list(labels), sizes, ids


def prepare_targets(boxes, labels, config):
    # Loader boxes already use resized-image xyxy pixels. Padding labels = -1.
    n = max(map(len, boxes))
    normalized = torch.zeros(len(boxes), n, 4)
    padded_labels = torch.full((len(boxes), n), -1, dtype=torch.long)
    for b, (xyxy, classes) in enumerate(zip(boxes, labels)):
        lo, hi = xyxy[:, :2], xyxy[:, 2:]
        normalized[b, :len(xyxy)] = torch.cat(((lo + hi) / 2, hi - lo), dim=-1) / config['input_size']
        padded_labels[b, :len(classes)] = classes
    # CPU assignment avoids thousands of tiny GPU operations in the current generator.
    return generate_yolo_targets_global(normalized, padded_labels, config['scaled_anchors'],
                                        config['grid_sizes'], NUM_CLASSES, collision_aware=config.get('collision_aware', False))


def batch_loss(model, batch, config, device, global_ignore=False):
    images, boxes, labels, _, _ = batch
    targets = prepare_targets(boxes, labels, config)
    outputs = model(images.to(device, non_blocking=True))
    anchors = config['scaled_anchors']
    # Original resized xyxy boxes already have the format required by all_gt_boxes.
    kwargs = dict(
        img_size=config['input_size'],
        all_gt_boxes=boxes if global_ignore else None,
        use_ciou=config.get('use_ciou', False),
        class_weights=config.get('class_weights', None)
    )
    assert len(outputs) == len(targets) == len(config['strides'])

    losses = [
        yolo_loss(
            p,
            t.to(device),
            anchors[3*i:3*i+3],
            NUM_CLASSES,
            scale_name=f'P{config["strides"][i].bit_length() - 1}',
            **kwargs
        )
        for i, (p, t) in enumerate(zip(outputs, targets))
    ]

    return sum(losses)


def run_epoch(model, loader, config, device, global_ignore, optimizer=None, accumulation=1):
    training = optimizer is not None
    model.train(training)
    if training:
        optimizer.zero_grad(set_to_none=True)
    total = 0.0
    bar = tqdm(loader, desc='Train' if training else 'Val loss', leave=False)
    with torch.set_grad_enabled(training):
        for step, batch in enumerate(bar):
            loss = batch_loss(model, batch, config, device, global_ignore)
            if not torch.isfinite(loss):
                raise RuntimeError(f'Non-finite loss at batch {step}')
            if training:
                # Correct divisor for the final (possibly shorter) accumulation group.
                group = min(accumulation, len(loader) - (step // accumulation) * accumulation)
                (loss / group).backward()
                if (step + 1) % accumulation == 0 or step + 1 == len(loader):
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0, error_if_nonfinite=True)
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
            total += loss.item()
            bar.set_postfix(loss=f'{total/(step+1):.3f}')
    return total / len(loader)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--train-root', default='VisDrone2019-DET-train')
    p.add_argument('--val-root', default='VisDrone2019-DET-val')
    p.add_argument('--anchors', default='anchors.json')
    p.add_argument('--input-size', type=int, default=None)
    p.add_argument('--epochs', type=int, default=50)
    p.add_argument('--batch-size', type=int, default=4)
    p.add_argument('--accumulation', type=int, default=4)
    p.add_argument('--lr', type=float, default=1e-4)
    p.add_argument('--warmup', type=int, default=3)
    p.add_argument('--workers', type=int, default=0)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--subset-size', type=int)
    p.add_argument('--fixed-image-id')
    p.add_argument('--global-ignore', action='store_true')
    p.add_argument('--no-val', action='store_true')
    p.add_argument('--output', default='runs/A_608_iou')
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--augment', action='store_true')
    p.add_argument('--collision-aware', action='store_true')
    p.add_argument('--ciou', action='store_true')
    p.add_argument('--class-weighted', action='store_true')
    args = p.parse_args()
    if min(args.epochs, args.batch_size, args.accumulation) < 1 or args.warmup < 0:
        p.error('Positive epochs, batch size and accumulation required; warmup >= 0.')
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    config = load_config(args.anchors, args.input_size)
    config['collision_aware'] = args.collision_aware
    config['use_ciou'] = args.ciou
    config['class_weights'] = (
        calculate_class_weights()
        if args.class_weighted
        else None
    )
    size = config['input_size']
    train = make_dataset(args.train_root, size, args.subset_size, args.fixed_image_id, augment=args.augment and args.fixed_image_id is None)
    def loader(dataset, shuffle):
        return DataLoader(dataset, batch_size=args.batch_size, shuffle=shuffle,
                          num_workers=args.workers, collate_fn=collate,
                          pin_memory=device.type == 'cuda')
    train_loader = loader(train, True)
    val_loader = None if args.no_val or args.fixed_image_id else loader(make_dataset(args.val_root, size), False)
    map_loader = None if val_loader is None else DataLoader(
        val_loader.dataset,
        batch_size=1,
        shuffle=False,
        collate_fn=collate
    )
    model = YOLOv3(NUM_CLASSES, config['scaled_anchors']).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    warmup = min(args.warmup, args.epochs - 1)
    cosine = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs-warmup, eta_min=args.lr*0.01)
    scheduler = cosine
    if warmup:
        linear = torch.optim.lr_scheduler.LinearLR(optimizer, start_factor=0.1, total_iters=warmup)
        scheduler = torch.optim.lr_scheduler.SequentialLR(optimizer, [linear, cosine], milestones=[warmup])
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    if (out / 'history.csv').exists():
        raise FileExistsError(f'{out} already contains a run; choose a new --output directory.')
    best = float('inf')
    print(
        f'Device={device}; size={size}; '
        f'anchors={config["method"]}; '
        f'global_ignore={args.global_ignore}; '
        f'collision_aware={args.collision_aware}'
    )
    with (out / 'history.csv').open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow([
            'epoch', 'lr', 'train_loss', 'val_loss',
            'map', 'map50', 'map75'
        ])
        best_map = -1.0
        for epoch in range(1, args.epochs + 1):
            lr = optimizer.param_groups[0]['lr']
            train_loss = run_epoch(model, train_loader, config, device, args.global_ignore, optimizer, args.accumulation)
            val_loss = None if val_loader is None else run_epoch(model, val_loader, config, device, args.global_ignore)
            ap = [None, None, None]
            if map_loader is not None:
                stats = evaluate(
                    model, map_loader, config, device,
                    output=out / 'validation_predictions',
                    max_det=500
                )

                ap = [
                    float(stats[k])
                    for k in ('map', 'map_50', 'map_75')
                ]
            scheduler.step()
            writer.writerow([epoch, lr, train_loss, val_loss, *ap])
            f.flush()
            checkpoint = dict(epoch=epoch, model_state_dict=model.state_dict(), optimizer_state_dict=optimizer.state_dict(),
                              scheduler_state_dict=scheduler.state_dict(), config=config, args=vars(args),
                              train_loss=train_loss, val_loss=val_loss)
            checkpoint.update(map=ap[0], map50=ap[1], map75=ap[2])
            torch.save(checkpoint, out / 'last.pth')
            if val_loss is not None and val_loss < best:
                best = val_loss
                torch.save(checkpoint, out / 'best_loss.pth')
            if ap[0] is not None and 0 <= ap[0] <= 1 and ap[0] > best_map:
                best_map = ap[0]
                torch.save(checkpoint, out / 'best_map.pth')
            print(
                f'Epoch {epoch}/{args.epochs}: '
                f'train={train_loss:.4f}, val={val_loss}, '
                f'mAP={ap[0]}, AP50={ap[1]}, AP75={ap[2]}, '
                f'lr={lr:.2e}, '
                f'box_loss={"CIoU" if args.ciou else "MSE"}'
            )


if __name__ == '__main__':
    main()
