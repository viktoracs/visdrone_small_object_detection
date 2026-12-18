# Small-Object Detection on VisDrone with YOLOv3 and ResNet-50

A custom PyTorch implementation of a YOLOv3-style detector adapted to aerial imagery. This project extends my [COCO object detector](https://github.com/viktoracs/yolov3) and explores the challenges of small-object detection through controlled experiments rather than adopting a newer detector.

## Architecture and training

- ResNet-50 backbone with ImageNet initialization (+FPN)
- 608 x 608 input
- Four detection heads (P2-P5, strides 4, 8, 16 and 32)
- 12 Euclidean K-means anchors (3 per head) 
- Best-anchor assignment based on shape IoU
- CIoU bounding-box regression, global objectness ignore mask and BCE classification
- Photometric and geometric augmentation (including original-resolution random cropping)
- Adam, batch size 4, gradient accumulation 4, 100-epoch cosine LR schedule, 3 warmup epochs and peak learning rate of 1e-4

## Dataset and findings

[VisDrone2019-DET](https://github.com/VisDrone/VisDrone-Dataset) contains challenging aerial scenes with crowded small objects and class imbalance. In the 6,471 training images, 54,625 of 343,204 valid boxes (15.92%) have at least one dimension below 4 pixels after resizing to 608 x 608.

Euclidean anchor clustering outperformed IoU-based clustering in the tested setup despite lower shape-IoU coverage. Adding P2 and 3 anchors reduced best-anchor assignment collisions from 7.98% to 2.36%. Approx. 99% of sub-8-pixel objects were assigned to P2.

## Results

### Local validation results (COCO-style AP - ignored regions are not fully handled) based on experiment K:

| Metric | Score |
|---|---:|
| mAP50:95 | 18.53% |
| AP50 | 35.67% |
| AP75 | 16.90% |

| Class | AP |
|---|---:|
| Pedestrian | 15.86% |
| People | 11.31% |
| Bicycle | 4.54% |
| Car | 49.58% |
| Van | 23.02% |
| Truck | 18.24% |
| Tricycle | 10.90% |
| Awning-tricycle | 5.12% |
| Bus | 30.92% |
| Motor | 15.77% |

The test-dev evaluation uses the [third-party Python port](https://github.com/tjiiv-cprg/visdrone-det-toolkit-python) of the official DET evaluation toolkit.

### VisDrone2019-DET-test-dev Results

| Metric | Score |
|---|---:|
| AP50:95 | 17.22% |
| AP50 | 34.03% |
| AP75 | 15.79% |
| AR1 | 1.27% |
| AR10 | 9.35% |
| AR100 | 23.32% |
| AR500 | 27.23% |

### Per-Class Average Precision (IoU 0.50:0.95)

| Class | Local Validation AP | Test-dev AP |
|---|---:|---:|
| Pedestrian | 15.86% | 7.82% |
| People | 11.31% | 4.51% |
| Bicycle | 4.54% | 2.46% |
| Car | 49.58% | 38.76% |
| Van | 23.02% | 15.48% |
| Truck | 18.24% | 15.96% |
| Tricycle | 10.90% | 7.71% |
| Awning-tricycle | 5.12% | 4.82% |
| Bus | 30.92% | 28.32% |
| Motor | 15.77% | 8.22% |

Evaluated using the [Python port of the official VisDrone DET toolkit](https://github.com/tjiiv-cprg/visdrone-det-toolkit-python).

## Usage

Install PyTorch and torchvision with CUDA support appropriate for your system, plus OpenCV, NumPy, tqdm, scikit-learn, matplotlib, torchmetrics and faster-coco-eval as required by the scripts.

Download the DET train/validation datasets from the official VisDrone repository and place them in the project directory. Regenerate the 12 Euclidean anchors with the anchor-calculation script or simply use `anchors.json`.

```bash
python train.py --augment --global-ignore --ciou --anchors anchors.json --epochs 100 --output runs/K_608_p2_crop_aug_100
```

Local evaluation of the best checkpoint:

```bash
python evaluate.py --checkpoint runs/K_608_p2_crop_aug_100/best_map.pth --output runs/K_608_p2_crop_aug_100/eval_best_map --max-det 500
```

Video inference on a VisDrone VID frame sequence (replace the source with a local sequence directory):

```bash
python visdrone_video_demo.py --checkpoint runs/K_608_p2_crop_aug_100/best_map.pth --source "VisDrone2019-VID-val/sequences/uav0000305_00000_v/" --output demo.mp4 --conf 0.5 --nms 0.5
```

This repository contains source code only. Datasets, anchor configuration files, trained weights, generated predictions and example videos are kept separately.
