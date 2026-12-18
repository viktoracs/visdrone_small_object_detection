import torch
import torch.nn.functional as F
from torchvision.ops import box_iou, complete_box_iou_loss

# Ignore mask is used to avoid penalizing predictions that have high IoU with any GT box (don't count as FPs)
# Ergo don't use only the highest-IoU anchor and punish the rest (it avoids contradictory supervision around real objects)
# Symptom: the loss heatmaps showed objectness blobs around GT boxes, because the model tried to predict objects there, but was penalized as FPs (for all non-assigned anchors)
# YOLO predicts in grid space, but must be judged in pixel space, because IoU lives there.


# Convert from center to corner format
def xywh_to_xyxy(xywh):
    x, y, w, h = xywh.unbind(-1)
    return torch.stack([
        x - w / 2,
        y - h / 2,
        x + w / 2,
        y + h / 2
    ], dim=-1)

# Still call the loss for all three scales
# all_gt_boxes=all_gt_boxes (inform each detection head about the existence of all objects)
def yolo_loss(pred, target, anchors, num_classes, scale_name="unknown", *, all_gt_boxes=None, img_size=608, use_ciou=False, class_weights=None):
    """
    Losses:
    1. Localization loss (xy_loss + wh_loss)
    2. Objectness loss (confidence loss for object-containing cells) -> TP / FN
    3. No-object loss (confidence loss for empty cells) -> FP / TN
    4. Classification loss (for object-containing cells)

    REMEMBER: 
    For each GT box:
        -> Compare against all 9 anchors and pick the best anchor by IoU
        -> The anchor determines the scale/grid/anchor assignment (this ensures each object is detected at the right resolution)

    Used loss types:    

    | Component            | Goal                         | Loss Function Used         | Type                       |
    | -------------------- | ---------------------------- | -------------------------- | -------------------------- |
    | Box (x, y, w, h)     | Predict boxes                | MSE (in log-space for w/h) | Regression                 |
    | Objectness           | Is there an object?          | BCE with logits            | Binary classification      |
    | No-object            | Avoid FPs                    | BCE with logits            | Binary classification      |
    | Classification       | Predict correct class (0-10) | BCE with logits            | Multi-class classification |
    """

    # Apply the same clamping for target and GT 
    LOG_WH_CLAMP = 5.0

    batch_size, C, S, _ = pred.shape
    
    num_anchors = len(anchors)

    # Safety check: expected channels
    expected_C = num_anchors * (5 + num_classes)
    assert C == expected_C, f"[I] Expected {expected_C} channels, got {C}"
    
    # Reshape from [B, 45, S, S] to [B, 3, S, S, 15] - because YOLOv3's predictions are structured per anchor and the loss logic assumes per-anchor indexing
    pred = pred.view(batch_size, num_anchors, 5 + num_classes, S, S).permute(0, 1, 3, 4, 2).contiguous()

    pred = pred.float()
    target = target.float()

    # Objectness
    pred_conf = pred[..., 4:5].clone()

    # Class logits 
    pred_class = pred[..., 5:].clone()
    
    # GT 
    target_boxes = target[..., 0:4]
    target_conf = target[..., 4:5].float()
    target_class = (target[..., 5:] == 1.0).float()
   
    # This checks whether there is a GT object assigned at each anchor/grid cell (boolean mask)
    object_mask = target_conf[..., 0] > 0

    # Safety check: ensure target_class shape matches num_classes
    assert target_class.shape[-1] == num_classes, f"[E] Target class shape mismatch: {target_class.shape[-1]} vs {num_classes}"

    # Prepare the anchor box sizes to be broadcasted into the shape of pred_boxes
    xy = torch.sigmoid(pred[..., 0:2])
    
    anchor_tensor = torch.tensor(anchors, dtype=torch.float32, device=pred.device).view(1, num_anchors, 1, 1, 2) 
  
    # Verify getting positives
    num_pos = object_mask.sum().clamp(min=1.0)

    # Decode predicted tw/th into width/height in pixels (predicted offsets by the model - log scale NOT pixel scale)
    pred_tw_th = pred[..., 2:4]

    log_pred_wh = pred_tw_th.clamp(-LOG_WH_CLAMP, LOG_WH_CLAMP)
    log_target_wh = target_boxes[..., 2:4].clamp(-LOG_WH_CLAMP, LOG_WH_CLAMP)

    pred_wh = anchor_tensor * torch.exp(log_pred_wh.clamp(-LOG_WH_CLAMP, LOG_WH_CLAMP))
    gt_wh = anchor_tensor * torch.exp(log_target_wh)
    
    stride = img_size / S

    grid_y, grid_x = torch.meshgrid(
        torch.arange(S, device=pred.device),
        torch.arange(S, device=pred.device),
        indexing="ij"
    )
    grid = torch.stack([grid_x, grid_y], dim=-1).view(1, 1, S, S, 2).float()
    
    # Decode centers to pixel space (YOLOv3-style supervision) 
    # Stable pixel-space decoding = gradients flow through xy only (not grid)  
    pred_xy_px = (xy * stride) + (grid * stride).detach()
    gt_xy_px   = (target_boxes[..., 0:2] + grid) * stride

    # -------
    # LOSSES:
    # -------

    # Delta in pixels (prevents multiplying the gradients by the stride)
    delta_xy_px = pred_xy_px - gt_xy_px

    # Normalize by stride so each scale contributes similarly
    delta_xy = delta_xy_px / stride

    # 1. Localization loss
    if use_ciou:

        if object_mask.any():

            # Decoded into pixel-space xyxy coordinates
            pred_boxes_pos = xywh_to_xyxy(
                torch.cat([
                    pred_xy_px[object_mask],
                    pred_wh[object_mask] * stride
                ], dim=-1)
            )

            gt_boxes_pos = xywh_to_xyxy(
                torch.cat([
                    gt_xy_px[object_mask],
                    gt_wh[object_mask] * stride
                ], dim=-1)
            )

            # CIoU is calculated only for assigned positive anchors
            box_loss = complete_box_iou_loss(
                pred_boxes_pos,
                gt_boxes_pos,
                reduction="sum"
            ) / num_pos

        else:
            box_loss = pred.new_tensor(0.0)

    else:

        # Original MSE regression loss
        delta_xy = (pred_xy_px - gt_xy_px) / stride

        xy_loss = torch.sum(
            object_mask.unsqueeze(-1).float()
            * delta_xy ** 2
        ) / num_pos

        wh_loss = torch.sum(
            object_mask.unsqueeze(-1).float()
            * (log_pred_wh - log_target_wh) ** 2
        ) / num_pos

        box_loss = xy_loss + wh_loss

    
    # Using BCE for objectness and classification
    # 2. Objectness loss (TP)
    if object_mask.any():
        pred_obj = pred_conf[object_mask].float()
        tgt_obj  = target_conf[object_mask].float()
        obj_loss = F.binary_cross_entropy_with_logits(pred_obj, tgt_obj, reduction="sum") / num_pos # Computed only for anchors assigned to a GT object 
    else:
        obj_loss = pred_conf.new_tensor(0.0)

    # ----------------------
    # YOLO ignore-IoU logic
    # ----------------------
    ignore_thresh = 0.5
    
    # Decode predicted boxes (pixel space)
    # Reuse stable pixel-space centers (grid must not influence gradients)
    pred_wh_px = pred_wh * stride
    with torch.no_grad():
        pred_boxes_xyxy = xywh_to_xyxy(torch.cat([pred_xy_px, pred_wh_px], dim=-1))

    # Decode GT boxes (pixel space)
    gt_xy_px = (target_boxes[..., 0:2] + grid) * stride
    gt_wh_px = gt_wh * stride
    gt_boxes_xyxy = xywh_to_xyxy(
        torch.cat([gt_xy_px, gt_wh_px], dim=-1)
    )

    ignore_mask = torch.zeros_like(
        object_mask, dtype=torch.bool
    )

    with torch.no_grad():

        for b in range(batch_size):

            if all_gt_boxes is not None:

                # All valid GT boxes in the image
                gt_b = all_gt_boxes[b].to(
                    device=pred.device,
                    dtype=torch.float32
                )

            else:

                # Original same-scale behavior
                gt_b = gt_boxes_xyxy[b][object_mask[b]]

            if gt_b.numel() == 0:
                continue

            pred_b = pred_boxes_xyxy[b].reshape(-1, 4)

            ious = box_iou(pred_b, gt_b)

            best_iou = ious.max(dim=1).values

            ignore_mask[b] = (
                best_iou.reshape(num_anchors, S, S)
                > ignore_thresh
            )
    
    # 3. No-object loss (negative anchors - FP) - new way with ignore mask (don't penalize any anchors that have high IoU with GT boxes)
    noobj_mask = (~object_mask) & (~ignore_mask)

    num_noobj = noobj_mask.sum().clamp(min=1.0)
    
    """
    # Standard BCE:
    if noobj_mask.any():

        pred_noobj = pred_conf[noobj_mask].float()
        tgt_noobj = target_conf[noobj_mask].float()

        no_obj_loss = F.binary_cross_entropy_with_logits(
            pred_noobj,
            tgt_noobj,
            reduction="sum"
        ) / num_noobj

    else:
        no_obj_loss = pred_conf.new_tensor(0.0)
    """

    # Weighted BCE: hard weight on confident FPs
    # With mean no-object BCE, the relatively few high-confidence FPs are diluted by thousands of easy background examples (small head alone: 76 x 76 x 3 = 17.328)
    # Thus confident FPs contribute much more strongly while already correct background FPs contribute very little.
    
    # Standard BCE: "Learn background everywhere."
    # Weighted BCE: "You already understand most background. Spend your gradient budget on the background you keep mistaking for objects." 
    
    if noobj_mask.any():

        pred_noobj = pred_conf[noobj_mask].float()
        tgt_noobj = target_conf[noobj_mask].float()

        bce = F.binary_cross_entropy_with_logits(
            pred_noobj,
            tgt_noobj,
            reduction="none"
        )

        p = torch.sigmoid(pred_noobj)
        gamma = 2.0
        hard_weight = p.detach().pow(gamma) # Assigns large weights to confident FPs (small values [=background] shrink proportionally much more)

        no_obj_loss = (
            (hard_weight * bce).sum()
            / (hard_weight.sum() + 1e-6) # Average over the effective hard-negative mass
        )

    else:
        no_obj_loss = pred_conf.new_tensor(0.0)    

    # 4. Classification loss (normalized over positive cells) - gather predicted logits and GT class indices at positive anchors
    pred_class_active = pred_class[object_mask]  # [N_pos, num_classes]
    target_onehot_active = target[..., 5:][object_mask].float() # [N_pos, C] one-hot

    # Safety check: ensure true one-hot
    target_onehot_active = (target_onehot_active > 0.5).float()

    # Number of positive classes (for the experiment)
    num_pos_anchors = pred_class_active.shape[0]

    """
    if pred_class_active.numel() == 0:
        class_loss = pred_class.new_tensor(0.0)
    else:
        class_loss = F.binary_cross_entropy_with_logits(pred_class_active, target_onehot_active, reduction="sum")
        class_loss = class_loss / (num_pos_anchors + 1e-6) # Only computed for positive anchors
    """

    if pred_class_active.numel() == 0:
        class_loss = pred_class.new_tensor(0.0)
    else:
        bce = F.binary_cross_entropy_with_logits(
            pred_class_active,
            target_onehot_active,
            reduction="none"
        )

        # Classification loss per positive anchor
        per_anchor_loss = bce.sum(dim=-1)

        if class_weights is not None:

            weights = torch.as_tensor(
                class_weights,
                dtype=pred.dtype,
                device=pred.device
            )

            # GT class of each positive anchor
            gt_classes = target_onehot_active.argmax(dim=-1)

            # Weight according to GT class frequency
            sample_weights = weights[gt_classes]

            class_loss = (
                (per_anchor_loss * sample_weights).sum()
                / sample_weights.sum().clamp(min=1e-6)
            )

        else:
            class_loss = (
                per_anchor_loss.sum()
                / (num_pos_anchors + 1e-6)
            )        

    # Interim loss logging for tracking during training
    """
    print(f"[I] Box Loss: {box_loss.item():.4f}, Objectness Loss: {obj_loss.item():.4f}, "
          f"No-Object Loss: {no_obj_loss.item():.4f}, Class Loss: {class_loss.item():.4f}")
    """
    

    # LOSS WEIGHTS (lambdas)

    # Boosts box regression, since "where?" is more important than "what?" in the beginning (this is a zero-sum game for gradient sharing - how to spend the budget?)
    lambda_box = 5.0

    # Objectness is the "glue" between regression and classification (punishes FNs)     
    lambda_obj = 1.0

    # Encourages the model to predicted objects (more FPs) instead of playing safe ("There is no object." - FN) in the early phase of the training (punishes FPs)
    lambda_noobj = 1.0
    
    # The model must learn first where objects are (regression + objectness) before it can learn what they are (classification).
    # Overweighting classification too early risks destabilizing anchor matching and objectness learning.
    lambda_cls = 1.0

    # Weighted total loss
    total_loss = (
        lambda_box * box_loss +
        lambda_obj * obj_loss +
        lambda_noobj * no_obj_loss +
        lambda_cls * class_loss
    ) 
    # Removed "/ batch_size", since loss values were already normalized (the classification branch got much less gradients). 
    # Loss magnitude should be independent of batch size.

    return total_loss