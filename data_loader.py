from torch.utils.data import Dataset
from pathlib import Path
from torchvision import transforms
import cv2
import torch
import numpy as np
import albumentations as A
import matplotlib.pyplot as plt
import matplotlib.patches as patches

# VisDrone annotation example:
"""
- 684: bbox_left (684 pixels from the left edge)
- 8: bbox_top (8 pixels from the top edge)
- 273: bbox_width (273 pixels wide)
- 116: bbox_height (116 pixels tall)
- 0: score (0 indicates this box is not evaluated as a valid target object)
- 0: object_category (0 = ignored region)
- 0: truncation (0 = no truncation)
- 0: occlusion (0 = no occlusion)
"""


class VisDrone_Dataset(Dataset):
    def __init__(self, input_size, image_dir, annotation_dir, augment=False, transform=None, subset_size=None, fixed_image_id=None):
        self.input_size = input_size
        self.image_dir = Path(image_dir)
        self.annotation_dir = Path(annotation_dir)
        self.augment = augment
        self.transform = transform
        self.crop_prob = 0.5
        self.crop_fraction_range = (0.67, 1.0)
        self.use_crop = True # If True = original-resolution crop (1. crop 2. resize), If False and self.stack_augmentations = False -> the old crop is used (1. resize 2. crop)
        self.stack_augmentations = False # If True and self.use_crop = True -> Both the old and the new original image size crop are used (stacked)
        """
        use_crop	stack_augmentations	Behavior
        False	    False	            Existing geometric augmentation (old crop = ypost-resize zoom)
        True	    False	            Original-resolution crop
        True	    True	            Both augmentations
        """
        
        # Photometric augmentation
        self.color_jitter = transforms.ColorJitter(
            brightness=0.2,
            contrast=0.2,
            saturation=0.2,
            hue=0.02
        )

        # 50% probability / zoom-in 1-1.5x / translate (x-y) 10%
        self.geometric_prob = 0.5
        self.scale_range = (1.0, 1.5)
        self.translate = 0.1

        self.image_paths = sorted(
            self.image_dir.glob("*.jpg")
        )

        # Select a specific image for overfitting tests
        if fixed_image_id is not None:

            self.image_paths = [
                path for path in self.image_paths
                if path.stem == str(fixed_image_id)
            ]

        # Select a dataset subset
        if subset_size is not None:
            self.image_paths = self.image_paths[:subset_size]

        # Safety check
        if len(self.image_paths) == 0:
            raise RuntimeError(
                f"[E] No matching images found in {self.image_dir}"
            )

        print(
            f"[I] Dataset contains "
            f"{len(self.image_paths)} images."
        )
       

    def __len__(self):
        return len(self.image_paths)

    def random_crop(self, image, boxes, labels):

        H, W = image.shape[:2]

        fraction = torch.empty(1).uniform_(
            *self.crop_fraction_range
        ).item()

        crop_w = max(1, int(W * fraction))
        crop_h = max(1, int(H * fraction))

        x0 = torch.randint(0, W - crop_w + 1, (1,)).item()
        y0 = torch.randint(0, H - crop_h + 1, (1,)).item()

        # Crop original-resolution image
        cropped = image[
            y0:y0 + crop_h,
            x0:x0 + crop_w
        ].copy()

        boxes = boxes.copy()

        area_before = (
            (boxes[:, 2] - boxes[:, 0]) *
            (boxes[:, 3] - boxes[:, 1])
        )

        # Translate boxes into crop coordinates
        boxes[:, [0, 2]] -= x0
        boxes[:, [1, 3]] -= y0

        # Clip boxes to crop boundaries
        boxes[:, [0, 2]] = np.clip(
            boxes[:, [0, 2]], 0, crop_w
        )
        boxes[:, [1, 3]] = np.clip(
            boxes[:, [1, 3]], 0, crop_h
        )

        bw = boxes[:, 2] - boxes[:, 0]
        bh = boxes[:, 3] - boxes[:, 1]

        # 30% visibility threshold
        visibility = (bw * bh) / (area_before + 1e-6)

        valid = (
            (bw > 0) &
            (bh > 0) &
            (visibility >= 0.3)
        )

        return cropped, boxes[valid], labels[valid]

    def random_geometric(self, image, boxes, labels):

        H, W = image.shape[:2]

        scale = torch.empty(1).uniform_(
            *self.scale_range
        ).item()

        tx = torch.empty(1).uniform_(
            -self.translate, self.translate
        ).item() * W

        ty = torch.empty(1).uniform_(
            -self.translate, self.translate
        ).item() * H

        # Scale around image center, then translate
        dx = (1 - scale) * W / 2 + tx
        dy = (1 - scale) * H / 2 + ty

        M = np.array([
            [scale, 0, dx],
            [0, scale, dy]
        ], dtype=np.float32)

        image = cv2.warpAffine(
            image, M, (W, H),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(114, 114, 114)
        )

        boxes = boxes.copy()

        # Apply identical transformation to boxes
        boxes[:, [0, 2]] = boxes[:, [0, 2]] * scale + dx
        boxes[:, [1, 3]] = boxes[:, [1, 3]] * scale + dy

        # Box area before clipping
        area_before = (
            (boxes[:, 2] - boxes[:, 0]) *
            (boxes[:, 3] - boxes[:, 1])
        )

        # Clip to image boundaries
        boxes[:, [0, 2]] = np.clip(boxes[:, [0, 2]], 0, W)
        boxes[:, [1, 3]] = np.clip(boxes[:, [1, 3]], 0, H)

        bw = boxes[:, 2] - boxes[:, 0]
        bh = boxes[:, 3] - boxes[:, 1]

        visibility = (bw * bh) / (area_before + 1e-6)

        # Remove invalid and heavily cropped objects
        valid = (
            (bw > 0) &
            (bh > 0) &
            (visibility >= 0.3)
        )

        return image, boxes[valid], labels[valid]

    def __getitem__(self, idx):
        
        # 2. Image loading

        image_path = self.image_paths[idx]

        annotation_path = (
            self.annotation_dir /  f"{image_path.stem}.txt" 
        )
       
        image_id = image_path.stem

        # Load image
        image = cv2.imread(str(image_path))

        if image is None:
            raise RuntimeError(
                f"[E] Failed to load image: {image_path}"
            )

        # OpenCV loads BGR images
        image = cv2.cvtColor(
            image, cv2.COLOR_BGR2RGB
        )

        # Store original dimensions
        original_size = image.shape[:2]
        H, W = original_size

        # 1. Annotation parsing

        boxes = []
        labels = []
        ignored_boxes = []
        metadata = []

        with open(annotation_path, "r") as f:

            for line in f:

                if not line.strip():
                    continue

                values = list(map(
                    int,
                    line.strip().rstrip(",").split(",")
                ))

                x, y, w, h, score, category, trunc, occ = values

                if w <= 0 or h <= 0:
                    continue

                # Convert xywh -> xyxy and clip
                x_min = max(0, min(x, W))
                y_min = max(0, min(y, H))

                x_max = max(0, min(x + w, W))
                y_max = max(0, min(y + h, H))

                # Verify valid box after clipping
                if x_max <= x_min or y_max <= y_min:
                    continue

                box = [x_min, y_min, x_max, y_max]

                # Ignored annotations
                if score == 0 or category == 0:
                    ignored_boxes.append(box)
                    continue

                # Only valid target categories
                if not 1 <= category <= 10:
                    continue

                boxes.append(box)

                # VisDrone IDs: 1-10
                # Model IDs: 0-9
                labels.append(category - 1)

                metadata.append({
                    "truncation": trunc,
                    "occlusion": occ
                })

        # 3. NumPy conversion

        boxes = np.asarray(
            boxes, dtype=np.float32
        ).reshape(-1, 4)

        labels = np.asarray(
            labels, dtype=np.int64
        )

        # 4. Augmentation horizontal flip

        if self.augment and torch.rand(()).item() < 0.5:
            image = cv2.flip(image, 1)

            x_min = boxes[:, 0].copy()
            x_max = boxes[:, 2].copy()

            boxes[:, 0] = W - x_max
            boxes[:, 2] = W - x_min

        if (
            self.augment
            and self.use_crop
            and torch.rand(()).item() < self.crop_prob
        ):
            image, boxes, labels = self.random_crop(
                image, boxes, labels
            )

        # 5. Resize image and boxes
        
        # OpenCV / NumPy images are: image.shape = (Height, Width, Channels)
        H_aug, W_aug = image.shape[:2]

        # Calculate bounding box scaling 
        scale_x = self.input_size / W_aug
        scale_y = self.input_size / H_aug

        # Resize image
        image = cv2.resize(
            image,
            (self.input_size, self.input_size),
            interpolation=cv2.INTER_LINEAR
        )

        # Resize bboxes
        boxes[:, [0, 2]] *= scale_x
        boxes[:, [1, 3]] *= scale_y

        if (
            self.augment
            and (not self.use_crop or self.stack_augmentations)
            and torch.rand(()).item() < self.geometric_prob
        ):
            image, boxes, labels = self.random_geometric(
                image, boxes, labels
            )
        
        # 6. Image transformation

        if self.augment:
            image = np.array(
                self.color_jitter(
                    transforms.ToPILImage()(image)
                )
            )
        
        if self.transform is not None:
            image = self.transform(image)
        else:
            image = (
                torch.from_numpy(image)
                .permute(2, 0, 1)
                .float() / 255.0
            )

        # 7. Final bounding box validation

        valid = (
            (boxes[:, 2] > boxes[:, 0]) &
            (boxes[:, 3] > boxes[:, 1])
        )
        boxes = boxes[valid]
        labels = labels[valid]
          
        # 8. Tensor converison

        boxes = torch.tensor(
            boxes, dtype=torch.float32
        )
        labels = torch.tensor(
            labels, dtype=torch.long
        )

    
        # 9. Safety checks

        valid_boxes = []
        valid_labels = []
        
        for box, label in zip(boxes, labels):
            if (box[2] > box[0]) and (box[3] > box[1]):  # Safety check: ensure valid width & height
                valid_boxes.append(box)
                valid_labels.append(label)

        # Safety check
        assert image.shape == (
            3,
            self.input_size,
            self.input_size
        )

        assert boxes.ndim == 2
        assert boxes.shape[1] == 4

        assert labels.ndim == 1
        assert len(boxes) == len(labels)

        assert (
            (labels >= 0) & (labels < 10)
        ).all()

        assert (
            (boxes >= 0) &
            (boxes <= self.input_size + 1e-4)
        ).all()

        return (
            image,
            boxes,
            labels,
            original_size,
            image_id
        )
"""
# Separate test code without "__main__" (just uncomment for testing data_loader.py)

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

dataset = VisDrone_Dataset(
    input_size=608,
    image_dir="VisDrone2019-DET-train/images",
    annotation_dir="VisDrone2019-DET-train/annotations",
    augment=True,
    transform=transform
)

print(len(dataset))

image, boxes, labels, original_size, image_id = dataset[0]

print("Image shape:", image.shape)
print("Boxes shape:", boxes.shape)
print("Labels shape:", labels.shape)

print("Original size:", original_size)
print("Image ID:", image_id)

print("First five boxes:", boxes[:5])
print("First five labels:", labels[:5])

import matplotlib.pyplot as plt
import matplotlib.patches as patches

CLASS_NAMES = [
    "pedestrian",
    "people",
    "bicycle",
    "car",
    "van",
    "truck",
    "tricycle",
    "awning-tricycle",
    "bus",
    "motor"
]

image, boxes, labels, _, image_id = dataset[0]

# Reverse ImageNet normalization for visualization
mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)

image_vis = image * std + mean
image_vis = image_vis.clamp(0, 1)

# CHW -> HWC for Matplotlib
image_np = image_vis.permute(1, 2, 0).numpy()

fig, ax = plt.subplots(figsize=(12, 12))

ax.imshow(image_np)

for box, label in zip(boxes, labels):

    x1, y1, x2, y2 = box.tolist()

    rect = patches.Rectangle(
        (x1, y1),
        x2 - x1,
        y2 - y1,
        linewidth=0.8,
        edgecolor="lime",
        facecolor="none"
    )

    ax.add_patch(rect)

    ax.text(
        x1,
        y1,
        CLASS_NAMES[label.item()],
        color="yellow",
        fontsize=5
    )

ax.set_title(image_id)
ax.axis("off")

plt.show()
"""