import torch
import torch.nn as nn
import torchvision.models as models
import torch.nn.functional as F
from torchvision.ops import batched_nms

"""
The model assumes 3x608x608 input.

Backbone:
- ResNet-50 pretrained on ImageNet (torchvision)
- Provides feature maps at strides 8, 16, 32
- Residual connections + BN + ReLU

Initialization:
- Backbone: ResNet-50
- YOLO heads:
    - Xavier weight init
    - Neutral bias init:
        tx, ty, tw, th = 0
        objectness = -4.5
        class logits = -4.5 (suppresses all classes initially)

Differences from canonical YOLOv3:
- Original YOLOv3 uses Darknet-53 + SGD
- This model uses ResNet-50 + Adam (anchor scaling follows YOLOv3 conventions)

Why this design:
- The assignment recommends pretrained backbones (ResNet-50 is available out of the box in torchvision)
- Custom fusion (FPN) needed to produce YOLO-compatible 76/38/19 maps

"""


class ConvBNLeaky(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()

        padding = (kernel_size - 1) // 2

        self.block = nn.Sequential(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=kernel_size,
                padding=padding,
                bias=False
            ),
            nn.BatchNorm2d(out_channels),
            nn.LeakyReLU(0.1, inplace=True)
        )

    def forward(self, x):
        return self.block(x)

class YOLOv3(nn.Module):
    def __init__(self, num_classes, anchors):
        super().__init__()
        self.num_classes = num_classes
        self.anchors = anchors
        if len(anchors) not in (9, 12):
            raise ValueError("Expected 9 or 12 anchors.")

        self.num_anchors = 3  # Anchors per head
        self.use_p2 = len(anchors) == 12

        # Backbone
        resnet = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)
        self.stem   = nn.Sequential(*list(resnet.children())[:4])
        self.layer1 = resnet.layer1  # C2 (152x152)
        self.layer2 = resnet.layer2  # C3 (76x76)
        self.layer3 = resnet.layer3  # C4 (38x38)
        self.layer4 = resnet.layer4  # C5 (19x19)

        # ============================================================================================================
        # YOLOv3-style feature fusion neck - Goal: bring deep semantic information into higher-resolution feature maps
        # ============================================================================================================

        # ------------------------------------------------------------
        # LARGE SCALE: 19×19
        # ResNet C5: 2048 channels
        # ------------------------------------------------------------
        self.large_block = nn.Sequential(
            ConvBNLeaky(2048, 512, 1),
            ConvBNLeaky(512, 1024, 3),
            ConvBNLeaky(1024, 512, 1),
        )

        self.large_pred = ConvBNLeaky(
            512,
            1024,
            3
        )

        self.det_head_large = nn.Conv2d(
            1024,
            self.num_anchors * (5 + num_classes),
            kernel_size=1
        )

        # Reduce P5 before upsampling toward the 38×38 scale
        self.large_route = ConvBNLeaky(
            512,
            256,
            1
        )


        # ------------------------------------------------------------
        # MEDIUM SCALE: 38×38
        # ResNet C4: 1024 channels
        #
        # lateral C4 = 512
        # upsampled P5 = 256
        # concat = 768
        # ------------------------------------------------------------
        self.medium_lateral = ConvBNLeaky(
            1024,
            512,
            1
        )

        self.medium_block = nn.Sequential(
            ConvBNLeaky(768, 256, 1),
            ConvBNLeaky(256, 512, 3),
            ConvBNLeaky(512, 256, 1),
        )

        self.medium_pred = ConvBNLeaky(
            256,
            512,
            3
        )

        self.det_head_medium = nn.Conv2d(
            512,
            self.num_anchors * (5 + num_classes),
            kernel_size=1
        )

        # Reduce P4 before upsampling toward the 76×76 scale
        self.medium_route = ConvBNLeaky(
            256,
            128,
            1
        )


        # ------------------------------------------------------------
        # SMALL SCALE: 76×76
        # ResNet C3: 512 channels
        #
        # lateral C3 = 256
        # upsampled P4 = 128
        # concat = 384
        # ------------------------------------------------------------
        self.small_lateral = ConvBNLeaky(
            512,
            256,
            1
        )

        self.small_block = nn.Sequential(
            ConvBNLeaky(384, 128, 1),
            ConvBNLeaky(128, 256, 3),
            ConvBNLeaky(256, 128, 1),
        )

        self.small_pred = ConvBNLeaky(
            128,
            256,
            3
        )

        self.det_head_small = nn.Conv2d(
            256,
            self.num_anchors * (5 + num_classes),
            kernel_size=1
        )
        
        # Activating the tiny scale (152x152)
        if self.use_p2:
            self.small_route = ConvBNLeaky(128, 64, 1)
            self.tiny_lateral = ConvBNLeaky(256, 128, 1)

            self.tiny_block = nn.Sequential(
                ConvBNLeaky(192, 64, 1),
                ConvBNLeaky(64, 128, 3),
                ConvBNLeaky(128, 64, 1),
            )

            self.tiny_pred = ConvBNLeaky(64, 128, 3)

            self.det_head_tiny = nn.Conv2d(
                128,
                self.num_anchors * (5 + num_classes),
                kernel_size=1
            )

        # YOLO detection head initialization patch
        heads = [self.det_head_small, self.det_head_medium, self.det_head_large]

        if self.use_p2:
            heads.append(self.det_head_tiny)

        for head in heads:
            # Xavier initialization (keeps early gradients stable)
            nn.init.xavier_uniform_(head.weight, gain=0.01)

            # YOLO-style bias initialization
            with torch.no_grad():
                bias = head.bias.view(self.num_anchors, 5 + num_classes)

                # Bounding box center (tx, ty) start neutral
                bias[:, 0] = 0.0    # tx
                bias[:, 1] = 0.0    # ty

                # tw, th start at 0 -> exp(0) = 1, so width/height = anchor size
                bias[:, 2] = 0.0    # tw
                bias[:, 3] = 0.0    # th

                # Objectness prior:
                # Set to -4.5 -> sigmoid(-4.5) ≈ 0.01 initial confidence.
                bias[:, 4] = -4.5   # objectness

                # Class scores suppressed initially:
                # sigmoid(4.5) ≈ 0.01
                bias[:, 5:] = -4.5  

                head.bias.copy_(bias.view(-1))

            head.bias.requires_grad = True

    def forward(self, x):

        # ============================================================
        # ResNet50 backbone
        # ============================================================

        x = self.stem(x)

        C2 = self.layer1(x)      
        C3 = self.layer2(C2)  
        C4 = self.layer3(C3)
        C5 = self.layer4(C4)


        # ============================================================
        # LARGE SCALE — 19×19
        # ============================================================

        P5 = self.large_block(C5)
        # [B, 512, 19, 19]

        large_features = self.large_pred(P5)
        # [B, 1024, 19, 19]

        out_large = self.det_head_large(large_features)
        # [B, 45, 19, 19]

        # Route large-scale features upward
        P5_route = self.large_route(P5)
        # [B, 256, 19, 19]

        P5_up = F.interpolate(
            P5_route,
            scale_factor=2,
            mode="nearest"
        )
        # [B, 256, 38, 38]


        # ============================================================
        # MEDIUM SCALE — 38×38
        # ============================================================

        C4_lateral = self.medium_lateral(C4)
        # [B, 512, 38, 38]

        P4 = torch.cat(
            [C4_lateral, P5_up],
            dim=1
        )
        # 512 + 256 = 768 channels

        P4 = self.medium_block(P4)
        # [B, 256, 38, 38]

        medium_features = self.medium_pred(P4)
        # [B, 512, 38, 38]

        out_medium = self.det_head_medium(medium_features)
        # [B, 45, 38, 38]

        # Route medium-scale features upward
        P4_route = self.medium_route(P4)
        # [B, 128, 38, 38]

        P4_up = F.interpolate(
            P4_route,
            scale_factor=2,
            mode="nearest"
        )
        # [B, 128, 76, 76]


        # ============================================================
        # SMALL SCALE — 76×76
        # ============================================================

        C3_lateral = self.small_lateral(C3)
        # [B, 256, 76, 76]

        P3 = torch.cat(
            [C3_lateral, P4_up],
            dim=1
        )
        # 256 + 128 = 384 channels

        P3 = self.small_block(P3)
        # [B, 128, 76, 76]

        small_features = self.small_pred(P3)
        # [B, 256, 76, 76]

        out_small = self.det_head_small(small_features)
        # [B, 45, 76, 76]

        # IMPORTANT: Keep the same order expected everywhere else
        if self.use_p2:
            P3_route = self.small_route(P3)

            P3_up = F.interpolate(
                P3_route,
                size=C2.shape[-2:],
                mode="nearest"
            )

            C2_lateral = self.tiny_lateral(C2)

            P2 = torch.cat([C2_lateral, P3_up], dim=1)
            P2 = self.tiny_block(P2)

            tiny_features = self.tiny_pred(P2)
            out_tiny = self.det_head_tiny(tiny_features)
            
            # Returning the tiny scale as well (152x152) 
            return [out_tiny, out_small, out_medium, out_large]
        
        # Keep the same order expected everywhere else
        return [out_small, out_medium, out_large]
    
    # Decodes YOLOv3 model outputs into bboxes, conf.scores (objectness + class probability) and class labels.
    # Stateless function (does not depend on model instance variables) 
    @staticmethod
    def decode_predictions(outputs, anchors, image_w, image_h, num_classes=10, conf_threshold=0.001, nms_threshold=0.5):
        """
        outputs: list of tensors from YOLOv3 model (small, medium, large scales)
        anchors: list of anchor boxes for each scale
        num_classes: mumber of object classes
        image_w: original image width
        image_h: original image height
        conf_threshold: conf.threshold for filtering detections before NMS (objectness × class probability)
        nms_threshold: IoU threshold for NMS

        Returns:
            List of dictionaries with 'boxes', 'scores', 'labels'

        YOLO decoding formula from the paper:
        bx = sigmoid(tx) + cx
        by = sigmoid(ty) + cy
        bw = pw * exp(tw)
        bh = ph * exp(th)
  
        Symbol	    Meaning	Explanation:            Explanation:
        tx, ty	    Model outputs	                Predicted offsets for box center within a grid cell (predicted offsets from the top-left corner of the grid cell)
        tw, th	    Model outputs	                Predicted log-space width and height relative to the anchor box
        cx, cy	    Grid cell coordinates	        The top-left cell offset in the grid, e.g., (7, 14)
        pw, ph	    Anchor box width & height	    Predefined anchor dimensions (e.g. [1.25, 1.625] in grid units)
        bx, by	    Final predicted center	        Offset into the grid cell, shifted by sigmoid(tx), sigmoid(ty)
        bw, bh	    Final predicted width/height    Anchor size scaled by exp(tw/th)
        """

        device = outputs[0].device
        batch_predictions = []
        num_scales = len(outputs)

        # Safety checks
        if num_scales not in (3, 4):
            raise ValueError("Expected 3 or 4 detection scales.")

        if len(anchors) != 3 * num_scales:
            raise ValueError("Anchor count does not match detection heads.")

        # P3, P4, P5 scales or P2, P3, P4, P5 scales 
        strides = [8, 16, 32] if num_scales == 3 else [4, 8, 16, 32] 

        anchor_groups = [
            anchors[3*i:3*i+3]
            for i in range(num_scales)
        ]

        all_boxes = []
        all_scores = []
        all_labels = []

        # Safety check:
        for i, out in enumerate(outputs): 
            if out.shape[1] != 3 * (num_classes + 5):
                raise ValueError(f"[E] output[{i}] shape invalid: {out.shape}")

        # Each output tensor corresponds to one scale: 76x76, 38x38, 19x19
        for scale_idx, output in enumerate(outputs): 
            grid_size = output.shape[-1]
            stride = strides[scale_idx]

            batch_size, _, grid_h, grid_w = output.shape
            num_anchors = len(anchor_groups[scale_idx])

            # Reshapes from (B, C, H, W) to (B, H, W, A, 15), where 45 = 3 anchors x (4 bbox + 1 obj + 10 class scores)
            output = output.permute(0, 2, 3, 1).contiguous() 
            
            output = output.view(batch_size, grid_h, grid_w, num_anchors, num_classes + 5) 
            
            scaled_anchors = anchor_groups[scale_idx] 
            anchor_w = torch.tensor([a[0] for a in scaled_anchors], device=output.device).view(1, 1, 1, num_anchors)
            anchor_h = torch.tensor([a[1] for a in scaled_anchors], device=output.device).view(1, 1, 1, num_anchors)

            anchor_w = anchor_w.expand(1, grid_h, grid_w, num_anchors)
            anchor_h = anchor_h.expand(1, grid_h, grid_w, num_anchors)

            # Generate grid coordinates for bbox decoding
            grid_y, grid_x = torch.meshgrid(
                torch.arange(grid_h, device=output.device).float(),
                torch.arange(grid_w, device=output.device).float(),
                indexing="ij"
            )

            # Broadcast grid coordinates to match output shape
            grid_x = grid_x.unsqueeze(0).unsqueeze(-1).expand(batch_size, grid_h, grid_w, num_anchors)
            grid_y = grid_y.unsqueeze(0).unsqueeze(-1).expand(batch_size, grid_h, grid_w, num_anchors)

            box_x = (torch.sigmoid(output[..., 0]) + grid_x) * stride 
            box_y = (torch.sigmoid(output[..., 1]) + grid_y) * stride

           
            # Aligned with YOLO_loss.py clamping for consistency (5.0) -> LOG_WH_CLAMP = 5.0
            tw = output[..., 2].clamp(min=-5.0, max=5.0)
            th = output[..., 3].clamp(min=-5.0, max=5.0)

            # Decode width and height using anchors (pixel-space decoding 608x608)
            box_w = torch.exp(tw) * anchor_w * stride
            box_h = torch.exp(th) * anchor_h * stride

            # Convert center format to corner format
            x_min = box_x - box_w / 2
            y_min = box_y - box_h / 2
            x_max = box_x + box_w / 2
            y_max = box_y + box_h / 2

            # Derive model input dimensions dynamically
            input_w = grid_w * stride
            input_h = grid_h * stride

            # Convert model space to original image space
            scale_x = image_w / input_w
            scale_y = image_h / input_h

            # Rescale FIRST, then clamp
            x_min = (x_min * scale_x).clamp(0, image_w)
            x_max = (x_max * scale_x).clamp(0, image_w)

            y_min = (y_min * scale_y).clamp(0, image_h)
            y_max = (y_max * scale_y).clamp(0, image_h)

            conf = torch.sigmoid(output[..., 4])
            
            # Clamping for preventing extreme logits (± inf from exploding weights)
            class_logits = output[..., 5:].clamp(min=-10, max=10)

            # Study: "We use logistic classifiers instead of softmax for class predictions. This lets us do multi-label classification"
            # BCE with sigmoid = each class prediction is independent, allowing multi-label detection
            class_probs = torch.sigmoid(class_logits) 

            # Compute final confidence score
            max_scores, max_labels = torch.max(class_probs, dim=-1)
            final_score = conf * max_scores
            mask = final_score > conf_threshold

            # Gathering predictions
            score = final_score[mask].view(-1).float()
            label = max_labels[mask].view(-1)
            
            # Safety clamp
            label = label.clamp(0, num_classes - 1) 
            
            box = torch.stack([
                x_min[mask].view(-1),
                y_min[mask].view(-1),
                x_max[mask].view(-1),
                y_max[mask].view(-1)
            ], dim=-1).float()

            all_scores.append(score)
            all_labels.append(label)
            all_boxes.append(box)

        # Combine and apply NMS across all scales
        all_scores = torch.cat(all_scores, dim=0)
        all_labels = torch.cat(all_labels, dim=0)
        all_labels = all_labels.clamp(0, num_classes - 1).to(dtype=torch.int64)
        assert all_labels.dtype == torch.int64, "[W] Labels must be int64 before NMS!"
        all_boxes = torch.cat(all_boxes, dim=0)

        # Clamp labels to avoid overflow
        all_labels = all_labels.clamp(0, num_classes - 1).to(dtype=torch.int64)


        keep = batched_nms(all_boxes, all_scores, all_labels, nms_threshold)
        unique_labels = all_labels[keep].unique()

        # After NMS
        unique_labels = all_labels[keep].unique()
        
        batch_predictions.append({
            "boxes": all_boxes[keep],
            "scores": all_scores[keep],
            "labels": all_labels[keep]
        })

        # Normal exit with predictions
        return batch_predictions