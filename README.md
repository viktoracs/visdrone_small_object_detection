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

Local validation results (COCO-style AP - ignored regions are not fully handled) based on experiment K:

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

The test-dev evaluation uses the [third-party Python port](https://github.com/tjiiv-cprg/visdrone-det-toolkit-python) of the official DET evaluation toolkit:

Evaluation completed. The performance of the detector is presented as follows.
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
