# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.ops import nms

from ultralytics.utils.metrics import OKS_SIGMA
from ultralytics.utils.ops import crop_mask, xywh2xyxy, xyxy2xywh
from ultralytics.utils.tal import RotatedTaskAlignedAssigner, TaskAlignedAssigner, dist2bbox, dist2rbox, make_anchors
from ultralytics.utils.torch_utils import autocast

from .metrics import bbox_iou, probiou
from .tal import bbox2dist


class VarifocalLoss(nn.Module):
    """
    Varifocal loss by Zhang et al.

    https://arxiv.org/abs/2008.13367.
    """

    def __init__(self):
        """Initialize the VarifocalLoss class."""
        super().__init__()

    @staticmethod
    def forward(pred_score, gt_score, label, alpha=0.75, gamma=2.0):
        """Computes varfocal loss."""
        weight = alpha * pred_score.sigmoid().pow(gamma) * (1 - label) + gt_score * label
        with autocast(enabled=False):
            loss = (
                (F.binary_cross_entropy_with_logits(pred_score.float(), gt_score.float(), reduction="none") * weight)
                .mean(1)
                .sum()
            )
        return loss


class FocalLoss(nn.Module):
    """Wraps focal loss around existing loss_fcn(), i.e. criteria = FocalLoss(nn.BCEWithLogitsLoss(), gamma=1.5)."""

    def __init__(self):
        """Initializer for FocalLoss class with no parameters."""
        super().__init__()

    @staticmethod
    def forward(pred, label, gamma=1.5, alpha=0.25):
        """Calculates and updates confusion matrix for object detection/classification tasks."""
        loss = F.binary_cross_entropy_with_logits(pred, label, reduction="none")
        # p_t = torch.exp(-loss)
        # loss *= self.alpha * (1.000001 - p_t) ** self.gamma  # non-zero power for gradient stability

        # TF implementation https://github.com/tensorflow/addons/blob/v0.7.1/tensorflow_addons/losses/focal_loss.py
        pred_prob = pred.sigmoid()  # prob from logits
        p_t = label * pred_prob + (1 - label) * (1 - pred_prob)
        modulating_factor = (1.0 - p_t) ** gamma
        loss *= modulating_factor
        if alpha > 0:
            alpha_factor = label * alpha + (1 - label) * (1 - alpha)
            loss *= alpha_factor
        return loss.mean(1).sum()


class DFLoss(nn.Module):
    """Criterion class for computing DFL losses during training."""

    def __init__(self, reg_max=16) -> None:
        """Initialize the DFL module."""
        super().__init__()
        self.reg_max = reg_max

    def __call__(self, pred_dist, target):
        """
        Return sum of left and right DFL losses.

        Distribution Focal Loss (DFL) proposed in Generalized Focal Loss
        https://ieeexplore.ieee.org/document/9792391
        """
        target = target.clamp_(0, self.reg_max - 1 - 0.01)
        tl = target.long()  # target left
        tr = tl + 1  # target right
        wl = tr - target  # weight left
        wr = 1 - wl  # weight right
        return (
            F.cross_entropy(pred_dist, tl.view(-1), reduction="none").view(tl.shape) * wl
            + F.cross_entropy(pred_dist, tr.view(-1), reduction="none").view(tl.shape) * wr
        ).mean(-1, keepdim=True)


class BboxLoss(nn.Module):
    """Criterion class for computing training losses during training."""

    def __init__(self, reg_max=16, nwd_gain=0.0, nwd_constant=32.0):
        """Initialize the BboxLoss module with regularization maximum and DFL settings."""
        super().__init__()
        self.dfl_loss = DFLoss(reg_max) if reg_max > 1 else None
        self.nwd_gain = float(nwd_gain)
        self.nwd_constant = float(nwd_constant)
        self.last_saw_diagnostics = {}

    @staticmethod
    def normalized_wasserstein_similarity(box1, box2, constant=32.0):
        """Compute NWD similarity after modelling axis-aligned boxes as 2-D Gaussians."""
        box1_xywh = xyxy2xywh(box1)
        box2_xywh = xyxy2xywh(box2)
        center_distance = (box1_xywh[..., :2] - box2_xywh[..., :2]).pow(2).sum(dim=-1, keepdim=True)
        size_distance = ((box1_xywh[..., 2:] - box2_xywh[..., 2:]) * 0.5).pow(2).sum(
            dim=-1, keepdim=True
        )
        wasserstein_distance = (center_distance + size_distance).clamp_min(0.0).sqrt()
        return torch.exp(-wasserstein_distance / constant)

    def forward(
        self,
        pred_dist,
        pred_bboxes,
        anchor_points,
        target_bboxes,
        target_scores,
        target_scores_sum,
        fg_mask,
        stride_tensor=None,
        positive_weights=None,
    ):
        """IoU loss."""
        weight = target_scores.sum(-1)[fg_mask].unsqueeze(-1)
        saw_weight = None if positive_weights is None else positive_weights[fg_mask].unsqueeze(-1).to(weight.dtype)
        effective_weight = weight if saw_weight is None else weight * saw_weight
        iou = bbox_iou(pred_bboxes[fg_mask], target_bboxes[fg_mask], xywh=False, CIoU=True)
        similarity = iou
        if self.nwd_gain:
            if stride_tensor is None:
                raise ValueError("stride_tensor is required when NWD localization is enabled")
            stride = stride_tensor.view(1, -1, 1).expand(pred_bboxes.shape[0], -1, -1)[fg_mask]
            nwd = self.normalized_wasserstein_similarity(
                pred_bboxes[fg_mask] * stride,
                target_bboxes[fg_mask] * stride,
                self.nwd_constant,
            )
            similarity = (1.0 - self.nwd_gain) * iou + self.nwd_gain * nwd
        unweighted_iou = ((1.0 - similarity) * weight).sum() / target_scores_sum
        loss_iou = ((1.0 - similarity) * effective_weight).sum() / target_scores_sum

        # DFL loss
        if self.dfl_loss:
            target_ltrb = bbox2dist(anchor_points, target_bboxes, self.dfl_loss.reg_max - 1)
            dfl_per_positive = self.dfl_loss(
                pred_dist[fg_mask].view(-1, self.dfl_loss.reg_max), target_ltrb[fg_mask]
            )
            unweighted_dfl = (dfl_per_positive * weight).sum() / target_scores_sum
            loss_dfl = (dfl_per_positive * effective_weight).sum() / target_scores_sum
        else:
            loss_dfl = torch.tensor(0.0).to(pred_dist.device)
            unweighted_dfl = loss_dfl

        self.last_saw_diagnostics = {
            "box_loss_before": float(unweighted_iou.detach()),
            "box_loss_after": float(loss_iou.detach()),
            "dfl_loss_before": float(unweighted_dfl.detach()),
            "dfl_loss_after": float(loss_dfl.detach()),
        }

        return loss_iou, loss_dfl


class SAWWeighting:
    """Matched-GT small-object weighting with quality-preserving positive normalization."""

    def __init__(self, reference_area, lambda_s=1.0, gamma=1.0, maximum=2.0, medium_boundary=None, eps=1e-8):
        self.reference_area = float(reference_area)
        self.lambda_s = float(lambda_s)
        self.gamma = float(gamma)
        self.maximum = float(maximum)
        self.medium_boundary = float(medium_boundary or reference_area)
        self.eps = float(eps)
        if self.reference_area <= 0.0:
            raise ValueError("SAW reference_area must be positive")
        if self.lambda_s < 0.0 or self.gamma <= 0.0 or self.maximum < 1.0:
            raise ValueError("SAW requires lambda_s >= 0, gamma > 0, and maximum >= 1")
        if self.medium_boundary < self.reference_area:
            raise ValueError("SAW medium_boundary must be >= reference_area")

    def raw_weights(self, area):
        """Return detached raw weights from normalized matched-GT area."""
        values = area.detach().float().clamp_min(0.0)
        emphasis = (1.0 - torch.sqrt(values / self.reference_area)).clamp_min(0.0).pow(self.gamma)
        return (1.0 + self.lambda_s * emphasis).clamp(1.0, self.maximum)

    def build(self, gt_bboxes, image_size, target_gt_idx, fg_mask, target_scores):
        """Map GT weights to positive anchors and preserve the total task-aligned quality weight."""
        anchor_weights = torch.ones_like(fg_mask, dtype=torch.float32)
        raw_anchor_weights = torch.ones_like(anchor_weights)
        matched_area = torch.zeros_like(anchor_weights)
        if not fg_mask.any() or gt_bboxes.shape[1] == 0:
            return anchor_weights, raw_anchor_weights, matched_area

        image_area = float(image_size[0].item() * image_size[1].item())
        gt_width = (gt_bboxes[..., 2] - gt_bboxes[..., 0]).clamp_min(0.0)
        gt_height = (gt_bboxes[..., 3] - gt_bboxes[..., 1]).clamp_min(0.0)
        gt_area = (gt_width * gt_height / max(image_area, self.eps)).detach().float()
        mapped_area = gt_area.gather(1, target_gt_idx.long().clamp(0, gt_area.shape[1] - 1))
        positive_area = mapped_area[fg_mask]
        raw_positive = self.raw_weights(positive_area)
        quality = target_scores.sum(dim=-1).detach().float()[fg_mask]
        normalizer = (raw_positive * quality).sum() / quality.sum().clamp_min(self.eps)
        normalized_positive = raw_positive / normalizer.clamp_min(self.eps)
        anchor_weights[fg_mask] = normalized_positive
        raw_anchor_weights[fg_mask] = raw_positive
        matched_area[fg_mask] = positive_area
        return anchor_weights.detach(), raw_anchor_weights.detach(), matched_area.detach()

    def diagnostics(self, weights, raw_weights, matched_area, fg_mask, target_scores):
        """Summarize detached per-batch weighting for audit logs."""
        if not fg_mask.any():
            return {
                "positive_count": 0,
                "raw_mean": 1.0,
                "raw_std": 0.0,
                "raw_max": 1.0,
                "normalized_mean": 1.0,
                "normalized_std": 0.0,
                "normalized_max": 1.0,
                "quality_weighted_normalized_mean": 1.0,
                "small_mean": None,
                "medium_mean": None,
                "large_mean": None,
                "raw_saturation_fraction": 0.0,
            }
        raw = raw_weights[fg_mask].float()
        normalized = weights[fg_mask].float()
        area = matched_area[fg_mask].float()
        quality = target_scores.sum(dim=-1).detach().float()[fg_mask]

        def group_mean(mask):
            return float(normalized[mask].mean()) if mask.any() else None

        small = area <= self.reference_area
        medium = (area > self.reference_area) & (area <= self.medium_boundary)
        large = area > self.medium_boundary
        return {
            "positive_count": int(fg_mask.sum()),
            "raw_mean": float(raw.mean()),
            "raw_std": float(raw.std(unbiased=False)),
            "raw_max": float(raw.max()),
            "normalized_mean": float(normalized.mean()),
            "normalized_std": float(normalized.std(unbiased=False)),
            "normalized_max": float(normalized.max()),
            "quality_weighted_normalized_mean": float(
                (normalized * quality).sum() / quality.sum().clamp_min(self.eps)
            ),
            "small_mean": group_mean(small),
            "medium_mean": group_mean(medium),
            "large_mean": group_mean(large),
            "raw_saturation_fraction": float((raw >= self.maximum - 1e-6).float().mean()),
        }


class P3DensityNormalizedHardNegativeLoss:
    """Suppress the most detector-like P3 background anchors without changing inference.

    For each image, the number of selected P3 background anchors is proportional to the
    annotated pollen count. Only the largest class logit at each selected anchor is
    penalized. Per-image averaging prevents dense images from dominating the batch.
    """

    def __init__(self, negatives_per_gt=1.0):
        self.negatives_per_gt = float(negatives_per_gt)
        if self.negatives_per_gt <= 0.0:
            raise ValueError("P3 hard-negative negatives_per_gt must be positive")
        self.last_diagnostics = {}

    def __call__(self, pred_scores, fg_mask, mask_gt, p3_anchor_count):
        """Return a density-normalized hard-background loss and detached diagnostics."""
        if p3_anchor_count <= 0 or p3_anchor_count > pred_scores.shape[1]:
            raise ValueError("p3_anchor_count must identify a non-empty prefix of the detection grid")

        p3_logits = pred_scores[:, :p3_anchor_count].float()
        p3_background = ~fg_mask[:, :p3_anchor_count]
        gt_counts = mask_gt[..., 0].sum(dim=1)
        image_losses = []
        selected_logits = []
        selected_total = 0
        background_total = int(p3_background.sum().item())

        for batch_index in range(pred_scores.shape[0]):
            background_logits = p3_logits[batch_index, p3_background[batch_index]]
            gt_count = int(gt_counts[batch_index].item())
            if gt_count == 0 or background_logits.numel() == 0:
                continue

            maximum_logits = background_logits.max(dim=-1).values
            requested = int(math.ceil(self.negatives_per_gt * gt_count))
            selected_count = min(requested, maximum_logits.numel())
            hard_logits = torch.topk(maximum_logits, k=selected_count, sorted=False).values
            image_losses.append(F.softplus(hard_logits).mean())
            selected_logits.append(hard_logits.detach())
            selected_total += selected_count

        if image_losses:
            loss = torch.stack(image_losses).mean()
            probabilities = torch.cat(selected_logits).sigmoid()
            mean_probability = float(probabilities.mean())
            maximum_probability = float(probabilities.max())
            active_images = len(image_losses)
        else:
            loss = pred_scores.sum() * 0.0
            mean_probability = 0.0
            maximum_probability = 0.0
            active_images = 0

        self.last_diagnostics = {
            "p3_bg_active_images": active_images,
            "p3_bg_background_count": background_total,
            "p3_bg_selected_count": selected_total,
            "p3_bg_selected_probability_mean": mean_probability,
            "p3_bg_selected_probability_max": maximum_probability,
            "p3_bg_raw_loss": float(loss.detach()),
        }
        return loss


class DecodedAlignedBackgroundSuppression:
    """Mine decoded, NMS-surviving background predictions for a training-only penalty."""

    def __init__(
        self,
        candidates_per_gt=2.0,
        max_candidates=1000,
        nms_iou=0.7,
        background_iou=0.1,
    ):
        self.candidates_per_gt = float(candidates_per_gt)
        self.max_candidates = int(max_candidates)
        self.nms_iou = float(nms_iou)
        self.background_iou = float(background_iou)
        self.last_diagnostics = {}
        if self.candidates_per_gt <= 0.0:
            raise ValueError("DAFPS candidates_per_gt must be positive")
        if self.max_candidates <= 0:
            raise ValueError("DAFPS max_candidates must be positive")
        if not 0.0 <= self.nms_iou <= 1.0:
            raise ValueError("DAFPS nms_iou must lie in [0, 1]")
        if not 0.0 <= self.background_iou < 1.0:
            raise ValueError("DAFPS background_iou must lie in [0, 1)")

    @staticmethod
    def pairwise_iou(boxes1, boxes2):
        """Return pairwise IoU for xyxy boxes in a shared coordinate system."""
        top_left = torch.maximum(boxes1[:, None, :2], boxes2[None, :, :2])
        bottom_right = torch.minimum(boxes1[:, None, 2:], boxes2[None, :, 2:])
        intersection = (bottom_right - top_left).clamp_min(0.0).prod(dim=-1)
        area1 = (boxes1[:, 2:] - boxes1[:, :2]).clamp_min(0.0).prod(dim=-1)
        area2 = (boxes2[:, 2:] - boxes2[:, :2]).clamp_min(0.0).prod(dim=-1)
        return intersection / (area1[:, None] + area2[None, :] - intersection).clamp_min(1e-8)

    def __call__(self, pred_scores, pred_bboxes_pixels, gt_bboxes, mask_gt):
        """Compute DAFPS while detaching every selection and geometric decision."""
        logits = pred_scores.float()
        boxes = pred_bboxes_pixels.float()
        gt_valid = mask_gt[..., 0].bool()
        image_losses = []
        selected_logits = []
        candidate_total = 0
        survivor_total = 0
        background_total = 0

        for batch_index in range(pred_scores.shape[0]):
            valid_gt_boxes = gt_bboxes[batch_index, gt_valid[batch_index]].float()
            gt_count = valid_gt_boxes.shape[0]
            if gt_count == 0:
                continue

            maximum_logits = logits[batch_index].max(dim=-1).values
            detached_scores = maximum_logits.detach().sigmoid()
            requested = int(math.ceil(self.candidates_per_gt * gt_count))
            candidate_count = min(requested, self.max_candidates, pred_scores.shape[1])
            candidate_indices = torch.topk(
                detached_scores, k=candidate_count, sorted=False
            ).indices
            candidate_total += candidate_count

            candidate_boxes = boxes[batch_index, candidate_indices].detach()
            candidate_scores = detached_scores[candidate_indices]
            kept_relative = nms(candidate_boxes, candidate_scores, self.nms_iou)
            survivor_indices = candidate_indices[kept_relative]
            survivor_total += int(survivor_indices.numel())
            if survivor_indices.numel() == 0:
                continue

            survivor_boxes = boxes[batch_index, survivor_indices].detach()
            maximum_gt_iou = self.pairwise_iou(
                survivor_boxes, valid_gt_boxes.detach()
            ).amax(dim=1)
            background_indices = survivor_indices[maximum_gt_iou < self.background_iou]
            if background_indices.numel() == 0:
                continue

            hard_logits = maximum_logits[background_indices]
            image_losses.append(F.softplus(hard_logits).mean())
            selected_logits.append(hard_logits.detach())
            background_total += int(background_indices.numel())

        if image_losses:
            loss = torch.stack(image_losses).mean()
            probabilities = torch.cat(selected_logits).sigmoid()
            probability_mean = float(probabilities.mean())
            probability_maximum = float(probabilities.max())
            active_images = len(image_losses)
        else:
            loss = pred_scores.sum() * 0.0
            probability_mean = 0.0
            probability_maximum = 0.0
            active_images = 0

        self.last_diagnostics = {
            "dafps_active_images": active_images,
            "dafps_candidate_count": candidate_total,
            "dafps_nms_survivor_count": survivor_total,
            "dafps_background_count": background_total,
            "dafps_background_probability_mean": probability_mean,
            "dafps_background_probability_max": probability_maximum,
            "dafps_raw_loss": float(loss.detach()),
        }
        return loss


class RotatedBboxLoss(BboxLoss):
    """Criterion class for computing training losses during training."""

    def __init__(self, reg_max):
        """Initialize the BboxLoss module with regularization maximum and DFL settings."""
        super().__init__(reg_max)

    def forward(self, pred_dist, pred_bboxes, anchor_points, target_bboxes, target_scores, target_scores_sum, fg_mask):
        """IoU loss."""
        weight = target_scores.sum(-1)[fg_mask].unsqueeze(-1)
        iou = probiou(pred_bboxes[fg_mask], target_bboxes[fg_mask])
        loss_iou = ((1.0 - iou) * weight).sum() / target_scores_sum

        # DFL loss
        if self.dfl_loss:
            target_ltrb = bbox2dist(anchor_points, xywh2xyxy(target_bboxes[..., :4]), self.dfl_loss.reg_max - 1)
            loss_dfl = self.dfl_loss(pred_dist[fg_mask].view(-1, self.dfl_loss.reg_max), target_ltrb[fg_mask]) * weight
            loss_dfl = loss_dfl.sum() / target_scores_sum
        else:
            loss_dfl = torch.tensor(0.0).to(pred_dist.device)

        return loss_iou, loss_dfl


class KeypointLoss(nn.Module):
    """Criterion class for computing training losses."""

    def __init__(self, sigmas) -> None:
        """Initialize the KeypointLoss class."""
        super().__init__()
        self.sigmas = sigmas

    def forward(self, pred_kpts, gt_kpts, kpt_mask, area):
        """Calculates keypoint loss factor and Euclidean distance loss for predicted and actual keypoints."""
        d = (pred_kpts[..., 0] - gt_kpts[..., 0]).pow(2) + (pred_kpts[..., 1] - gt_kpts[..., 1]).pow(2)
        kpt_loss_factor = kpt_mask.shape[1] / (torch.sum(kpt_mask != 0, dim=1) + 1e-9)
        # e = d / (2 * (area * self.sigmas) ** 2 + 1e-9)  # from formula
        e = d / ((2 * self.sigmas).pow(2) * (area + 1e-9) * 2)  # from cocoeval
        return (kpt_loss_factor.view(-1, 1) * ((1 - torch.exp(-e)) * kpt_mask)).mean()


class v8DetectionLoss:
    """Criterion class for computing training losses."""

    def __init__(self, model, tal_topk=10):  # model must be de-paralleled
        """Initializes v8DetectionLoss with the model, defining model-related properties and BCE loss function."""
        device = next(model.parameters()).device  # get model device
        h = model.args  # hyperparameters

        m = model.model[-1]  # Detect() module
        self.bce = nn.BCEWithLogitsLoss(reduction="none")
        hierarchy = model.yaml.get("fertility_hierarchy", {})
        hierarchy = hierarchy if isinstance(hierarchy, dict) else {}
        self.hierarchy_gain = float(hierarchy.get("gain", 0.0))
        self.hierarchy_fertile_class = int(hierarchy.get("fertile_class", 0))
        self.hierarchy_sterile_classes = tuple(int(index) for index in hierarchy.get("sterile_classes", [1, 2, 3]))
        rate_consistency = model.yaml.get("fertility_rate_consistency", {})
        rate_consistency = rate_consistency if isinstance(rate_consistency, dict) else {}
        self.rate_consistency_gain = float(rate_consistency.get("gain", 0.0))
        self.rate_consistency_beta = float(rate_consistency.get("beta", 0.02))
        nwd = model.yaml.get("tiny_object_nwd", {})
        nwd = nwd if isinstance(nwd, dict) else {}
        self.nwd_gain = float(nwd.get("gain", 0.0))
        self.nwd_constant = float(nwd.get("constant", 32.0))
        saw = model.yaml.get("small_object_aware_weighting", {})
        saw = saw if isinstance(saw, dict) else {}
        self.saw_enabled = bool(saw.get("enabled", False))
        self.saw_lambda = float(saw.get("lambda_s", 1.0))
        self.saw_gamma = float(saw.get("gamma", 1.0))
        self.saw_maximum = float(saw.get("maximum", 2.0))
        self.saw_reference_area = float(saw.get("reference_area", 0.0))
        self.saw_medium_boundary = float(saw.get("medium_boundary", self.saw_reference_area))
        self.saw_on_fad = bool(saw.get("saw_on_fad", False))
        # Backward-compatible defaults reproduce the preregistered joint SAW.
        # The follow-up causal ablation can independently weight the positive
        # classification entry and the box/DFL localization terms.
        self.saw_apply_classification = bool(saw.get("apply_classification", True))
        self.saw_apply_localization = bool(saw.get("apply_localization", True))
        p3_background = model.yaml.get("p3_hard_negative_calibration", {})
        p3_background = p3_background if isinstance(p3_background, dict) else {}
        self.p3_bg_enabled = bool(p3_background.get("enabled", False))
        self.p3_bg_gain = float(p3_background.get("gain", 0.0))
        self.p3_bg_negatives_per_gt = float(p3_background.get("negatives_per_gt", 1.0))
        self.p3_bg_start_epoch = int(p3_background.get("start_epoch", 20))
        self.p3_bg_ramp_epochs = int(p3_background.get("ramp_epochs", 40))
        dafps = model.yaml.get("decoded_aligned_false_positive_suppression", {})
        dafps = dafps if isinstance(dafps, dict) else {}
        self.dafps_enabled = bool(dafps.get("enabled", False))
        self.dafps_gain = float(dafps.get("gain", 0.0))
        self.dafps_candidates_per_gt = float(dafps.get("candidates_per_gt", 2.0))
        self.dafps_max_candidates = int(dafps.get("max_candidates", 1000))
        self.dafps_nms_iou = float(dafps.get("nms_iou", 0.7))
        self.dafps_background_iou = float(dafps.get("background_iou", 0.1))
        self.dafps_start_epoch = int(dafps.get("start_epoch", 60))
        self.dafps_ramp_epochs = int(dafps.get("ramp_epochs", 40))
        auxiliary = model.yaml.get("fertility_aux_distillation", {})
        auxiliary = auxiliary if isinstance(auxiliary, dict) else {}
        self.auxiliary_gain = float(auxiliary.get("aux_gain", 0.0))
        self.distillation_gain = float(auxiliary.get("kd_gain", 0.0))
        self.distillation_temperature = float(auxiliary.get("temperature", 2.0))
        self.auxiliary_ema_enabled = bool(auxiliary.get("ema_teacher", False))
        self.auxiliary_ema_momentum = float(auxiliary.get("ema_momentum", 0.999))
        self.auxiliary_ema_start_epoch = int(auxiliary.get("ema_start_epoch", 20))
        self.auxiliary_ema_ramp_epochs = int(auxiliary.get("ema_ramp_epochs", 40))
        self.auxiliary_confidence_power = float(auxiliary.get("confidence_power", 1.0))
        self.auxiliary_entropy_power = float(auxiliary.get("entropy_power", 1.0))
        self.auxiliary_difficulty_power = float(auxiliary.get("difficulty_power", 1.0))
        conditional = model.yaml.get("conditional_hierarchy", {})
        conditional = conditional if isinstance(conditional, dict) else {}
        self.conditional_enabled = bool(conditional.get("enabled", False))
        self.conditional_mode = str(conditional.get("mode", "main"))
        self.conditional_fertility_gain = float(conditional.get("fertility_gain", 1.0))
        self.conditional_subtype_gain = float(conditional.get("subtype_gain", 1.0))
        self.conditional_cb_beta = float(conditional.get("cb_beta", 0.999))
        self.conditional_cb_max_weight = float(conditional.get("cb_max_weight", 3.0))
        self.conditional_subtype_counts = tuple(
            float(value) for value in conditional.get("subtype_counts", [6571, 3093, 539])
        )
        self.conditional_ema_momentum = float(conditional.get("ema_momentum", 0.999))
        self.conditional_kd_gain = float(conditional.get("ema_kd_gain", 0.0))
        self.conditional_kd_temperature = float(conditional.get("ema_temperature", 2.0))
        self.conditional_kd_start_epoch = int(conditional.get("ema_start_epoch", 20))
        self.conditional_kd_ramp_epochs = int(conditional.get("ema_ramp_epochs", 40))
        self.conditional_confidence_power = float(conditional.get("confidence_power", 1.0))
        self.conditional_entropy_power = float(conditional.get("entropy_power", 1.0))
        self.conditional_difficulty_power = float(conditional.get("difficulty_power", 1.0))
        self.hyp = h
        self.head = m
        self.stride = m.stride  # model strides
        self.nc = m.nc  # number of classes
        self.no = m.nc + m.reg_max * 4
        self.reg_max = m.reg_max
        self.device = device

        self.use_dfl = m.reg_max > 1

        self.assigner = TaskAlignedAssigner(topk=tal_topk, num_classes=self.nc, alpha=0.5, beta=6.0)
        self.bbox_loss = BboxLoss(m.reg_max, self.nwd_gain, self.nwd_constant).to(device)
        self.proj = torch.arange(m.reg_max, dtype=torch.float, device=device)
        self.saw = None
        self.saw_last_diagnostics = {}
        self.p3_bg_loss = None
        self.p3_bg_last_diagnostics = {}
        self.dafps_loss = None
        self.dafps_last_diagnostics = {}
        if self.saw_enabled:
            self.saw = SAWWeighting(
                reference_area=self.saw_reference_area,
                lambda_s=self.saw_lambda,
                gamma=self.saw_gamma,
                maximum=self.saw_maximum,
                medium_boundary=self.saw_medium_boundary,
            )
            if self.saw_on_fad:
                raise ValueError("saw_on_fad=true is outside the frozen protocol; use saw_on_fad=false")
            if not (self.saw_apply_classification or self.saw_apply_localization):
                raise ValueError("SAW must enable apply_classification, apply_localization, or both")
        if self.p3_bg_enabled:
            if self.p3_bg_gain <= 0.0:
                raise ValueError("P3 hard-negative gain must be positive when enabled")
            if self.p3_bg_ramp_epochs <= 0:
                raise ValueError("P3 hard-negative ramp_epochs must be positive")
            if self.p3_bg_start_epoch < 0:
                raise ValueError("P3 hard-negative start_epoch must be non-negative")
            self.p3_bg_loss = P3DensityNormalizedHardNegativeLoss(self.p3_bg_negatives_per_gt)
        if self.dafps_enabled:
            if self.p3_bg_enabled:
                raise ValueError("DAFPS and P3 hard-negative calibration are mutually exclusive")
            if self.dafps_gain <= 0.0:
                raise ValueError("DAFPS gain must be positive when enabled")
            if self.dafps_start_epoch < 0 or self.dafps_ramp_epochs <= 0:
                raise ValueError("DAFPS schedule requires non-negative start and positive ramp epochs")
            self.dafps_loss = DecodedAlignedBackgroundSuppression(
                candidates_per_gt=self.dafps_candidates_per_gt,
                max_candidates=self.dafps_max_candidates,
                nms_iou=self.dafps_nms_iou,
                background_iou=self.dafps_background_iou,
            )

        if self.hierarchy_gain or self.rate_consistency_gain:
            hierarchy_classes = {self.hierarchy_fertile_class, *self.hierarchy_sterile_classes}
            if self.nc != 4 or hierarchy_classes != set(range(self.nc)):
                raise ValueError(
                    "fertility objectives require exactly four classes partitioned into one fertile and three sterile classes"
                )
        if self.rate_consistency_gain < 0.0:
            raise ValueError("fertility_rate_consistency gain must be non-negative")
        if self.rate_consistency_beta <= 0.0:
            raise ValueError("fertility_rate_consistency beta must be positive")
        if not 0.0 <= self.nwd_gain <= 1.0:
            raise ValueError("tiny_object_nwd gain must lie in [0, 1]")
        if self.nwd_constant <= 0.0:
            raise ValueError("tiny_object_nwd constant must be positive")
        if self.auxiliary_gain < 0.0 or self.distillation_gain < 0.0:
            raise ValueError("fertility auxiliary and distillation gains must be non-negative")
        if self.distillation_temperature <= 0.0:
            raise ValueError("fertility distillation temperature must be positive")
        if (self.auxiliary_gain or self.distillation_gain) and not hasattr(m, "aux_cv3"):
            raise ValueError("fertility_aux_distillation requires a FertilityAuxDetect head")
        if self.auxiliary_ema_enabled:
            if not hasattr(m, "ema_aux_outputs"):
                raise ValueError("EMA fertility distillation requires an EMA-capable FertilityAuxDetect head")
            if not 0.0 <= self.auxiliary_ema_momentum < 1.0:
                raise ValueError("fertility auxiliary ema_momentum must lie in [0, 1)")
            if self.auxiliary_ema_ramp_epochs <= 0:
                raise ValueError("fertility auxiliary ema_ramp_epochs must be positive")
            self.head.ema_momentum = self.auxiliary_ema_momentum
        if self.conditional_enabled:
            if self.nc != 4 or not hasattr(m, "hierarchy_outputs"):
                raise ValueError("conditional_hierarchy requires a four-class ConditionalHierarchyDetect head")
            if self.conditional_fertility_gain < 0.0 or self.conditional_subtype_gain < 0.0:
                raise ValueError("conditional hierarchy gains must be non-negative")
            if self.conditional_mode not in {"main", "auxiliary"}:
                raise ValueError("conditional_hierarchy mode must be 'main' or 'auxiliary'")
            if not 0.0 <= self.conditional_cb_beta < 1.0:
                raise ValueError("conditional_hierarchy cb_beta must lie in [0, 1)")
            if self.conditional_cb_max_weight <= 0.0:
                raise ValueError("conditional_hierarchy cb_max_weight must be positive")
            if len(self.conditional_subtype_counts) != 3 or min(self.conditional_subtype_counts) <= 0.0:
                raise ValueError("conditional_hierarchy requires three positive subtype counts")
            if not 0.0 <= self.conditional_ema_momentum < 1.0:
                raise ValueError("conditional_hierarchy ema_momentum must lie in [0, 1)")
            if self.conditional_kd_gain < 0.0 or self.conditional_kd_temperature <= 0.0:
                raise ValueError("conditional hierarchy EMA distillation settings are invalid")
            if self.conditional_kd_ramp_epochs <= 0:
                raise ValueError("conditional_hierarchy ema_ramp_epochs must be positive")
            counts = torch.tensor(self.conditional_subtype_counts, dtype=torch.float32, device=device)
            if self.conditional_cb_beta == 0.0:
                weights = torch.ones_like(counts)
            else:
                weights = (1.0 - self.conditional_cb_beta) / (
                    1.0 - torch.pow(torch.full_like(counts, self.conditional_cb_beta), counts)
                )
            weights = weights / weights.mean().clamp_min(torch.finfo(weights.dtype).eps)
            weights = weights.clamp(max=self.conditional_cb_max_weight)
            self.conditional_subtype_weights = weights / weights.mean().clamp_min(
                torch.finfo(weights.dtype).eps
            )
            self.head.ema_momentum = self.conditional_ema_momentum
        else:
            self.conditional_subtype_weights = torch.ones(3, dtype=torch.float32, device=device)

    @staticmethod
    def logical_or_logits(logits):
        """Return the stable logit of the union of independent sigmoid events."""
        logits = logits.float()
        log_p_none = F.logsigmoid(-logits).sum(dim=-1)
        log_p_any = torch.log((-torch.expm1(log_p_none)).clamp_min(torch.finfo(logits.dtype).tiny))
        return log_p_any - log_p_none

    def hierarchy_classification_loss(self, pred_scores, target_scores, target_scores_sum):
        """Compute fertile-versus-sterile auxiliary BCE while retaining four-class outputs."""
        fertile_logits = pred_scores[..., self.hierarchy_fertile_class]
        sterile_logits = self.logical_or_logits(pred_scores[..., self.hierarchy_sterile_classes])
        group_logits = torch.stack((fertile_logits, sterile_logits), dim=-1)
        fertile_targets = target_scores[..., self.hierarchy_fertile_class]
        sterile_targets = target_scores[..., self.hierarchy_sterile_classes].amax(dim=-1)
        group_targets = torch.stack((fertile_targets, sterile_targets), dim=-1).to(pred_scores.dtype)
        return self.bce(group_logits, group_targets).sum() / target_scores_sum

    def fertility_rate_consistency_loss(
        self, pred_scores, target_scores, fg_mask, target_gt_idx, gt_labels, mask_gt
    ):
        """Align each image's differentiable fertile proportion with its annotated proportion.

        Task-aligned positives are first pooled per ground-truth pollen grain, preventing a grain
        with more assigned anchors from dominating the image-level rate. The loss is used only in
        training and therefore adds no parameters, FLOPs, or latency at inference.
        """
        probabilities = pred_scores.float().sigmoid()
        fertile_probability = probabilities[..., self.hierarchy_fertile_class]
        sterile_probability = 1.0 - (1.0 - probabilities[..., self.hierarchy_sterile_classes]).prod(dim=-1)
        anchor_fertile_rate = fertile_probability / (
            fertile_probability + sterile_probability
        ).clamp_min(torch.finfo(probabilities.dtype).eps)

        image_losses = []
        padded_ground_truth_count = gt_labels.shape[1]
        for batch_index in range(pred_scores.shape[0]):
            positive = fg_mask[batch_index]
            if padded_ground_truth_count == 0 or not positive.any():
                continue

            gt_indices = target_gt_idx[batch_index, positive].long()
            quality = target_scores[batch_index, positive].sum(dim=-1).float()
            pooled_numerator = torch.zeros(
                padded_ground_truth_count, device=pred_scores.device, dtype=torch.float32
            )
            pooled_denominator = torch.zeros_like(pooled_numerator)
            pooled_numerator.scatter_add_(
                0, gt_indices, quality * anchor_fertile_rate[batch_index, positive]
            )
            pooled_denominator.scatter_add_(0, gt_indices, quality)
            assigned = (pooled_denominator > 0) & mask_gt[batch_index, :, 0].bool()
            if not assigned.any():
                continue

            predicted_per_grain = pooled_numerator[assigned] / pooled_denominator[assigned]
            predicted_rate = predicted_per_grain.mean()
            fertile_targets = gt_labels[batch_index, :, 0].long().eq(
                self.hierarchy_fertile_class
            )
            target_rate = fertile_targets[assigned].float().mean()
            image_losses.append(
                F.smooth_l1_loss(
                    predicted_rate,
                    target_rate,
                    reduction="mean",
                    beta=self.rate_consistency_beta,
                )
            )

        if not image_losses:
            return pred_scores.sum() * 0.0
        return torch.stack(image_losses).mean()

    def fertility_auxiliary_losses(self, pred_scores, target_scores, target_scores_sum, fg_mask):
        """Supervise the training-only binary head and distill it into four-class group logits."""
        auxiliary_outputs = self.head.aux_outputs
        if auxiliary_outputs is None:
            raise RuntimeError("binary auxiliary outputs are unavailable during training")
        batch_size = pred_scores.shape[0]
        auxiliary_scores = torch.cat(
            [output.view(batch_size, 2, -1) for output in auxiliary_outputs], dim=2
        ).permute(0, 2, 1).contiguous()
        if auxiliary_scores.shape[:2] != pred_scores.shape[:2]:
            raise RuntimeError("binary auxiliary and main detection grids are not aligned")

        fertile_targets = target_scores[..., self.hierarchy_fertile_class]
        sterile_targets = target_scores[..., self.hierarchy_sterile_classes].amax(dim=-1)
        auxiliary_targets = torch.stack((fertile_targets, sterile_targets), dim=-1).to(auxiliary_scores.dtype)
        auxiliary_loss = self.bce(auxiliary_scores, auxiliary_targets).sum() / target_scores_sum

        if not fg_mask.any():
            return auxiliary_loss, pred_scores.sum() * 0.0
        temperature = self.distillation_temperature
        fertile_logits = pred_scores[..., self.hierarchy_fertile_class]
        sterile_logits = self.logical_or_logits(pred_scores[..., self.hierarchy_sterile_classes])
        student_group_logits = torch.stack((fertile_logits, sterile_logits), dim=-1).float()
        teacher_scores = auxiliary_scores
        schedule = 1.0
        if self.auxiliary_ema_enabled:
            ema_outputs = self.head.ema_aux_outputs
            if ema_outputs is None:
                return auxiliary_loss, pred_scores.sum() * 0.0
            teacher_scores = torch.cat(
                [output.view(batch_size, 2, -1) for output in ema_outputs], dim=2
            ).permute(0, 2, 1).contiguous()
            epoch = int(getattr(self.head, "current_epoch", 0))
            schedule = max(
                0.0,
                min(1.0, (epoch - self.auxiliary_ema_start_epoch) / self.auxiliary_ema_ramp_epochs),
            )
            if schedule == 0.0:
                return auxiliary_loss, pred_scores.sum() * 0.0

        teacher_probabilities = F.softmax(teacher_scores.float() / temperature, dim=-1).detach()
        student_log_probabilities = F.log_softmax(student_group_logits / temperature, dim=-1)
        teacher_log_probabilities = teacher_probabilities.clamp_min(torch.finfo(torch.float32).tiny).log()
        kl_per_anchor = (
            teacher_probabilities * (teacher_log_probabilities - student_log_probabilities)
        ).sum(dim=-1) * (temperature**2)
        quality = target_scores.sum(dim=-1).float()
        weights = quality
        if self.auxiliary_ema_enabled:
            teacher_probability = F.softmax(teacher_scores.float(), dim=-1).detach()
            student_probability = F.softmax(student_group_logits, dim=-1)
            confidence = teacher_probability.amax(dim=-1)
            entropy = -(teacher_probability * teacher_probability.clamp_min(1e-8).log()).sum(dim=-1)
            reliability = (1.0 - entropy / math.log(2.0)).clamp(0.0, 1.0)
            difficulty = (
                1.0 - (student_probability[..., 0] - student_probability[..., 1]).abs()
            ).clamp(0.0, 1.0)
            weights = (
                quality
                * confidence.pow(self.auxiliary_confidence_power)
                * reliability.pow(self.auxiliary_entropy_power)
                * difficulty.pow(self.auxiliary_difficulty_power)
            )
        selected_weights = weights[fg_mask]
        distillation_loss = (
            kl_per_anchor[fg_mask] * selected_weights
        ).sum() / selected_weights.sum().clamp_min(1e-8)
        distillation_loss *= schedule
        return auxiliary_loss, distillation_loss

    def conditional_raw_outputs(self, batch_size, pred_scores):
        """Flatten transient conditional hierarchy and EMA tensors onto the standard detection grid."""
        outputs = self.head.hierarchy_outputs
        if outputs is None:
            raise RuntimeError("conditional hierarchy outputs are unavailable during training")
        raw = torch.cat([output.view(batch_size, 5, -1) for output in outputs], dim=2)
        raw = raw.permute(0, 2, 1).contiguous()
        if raw.shape[:2] != pred_scores.shape[:2]:
            raise RuntimeError("conditional hierarchy and standard detection grids are not aligned")

        ema_outputs = self.head.ema_fertility_outputs
        ema = None
        if ema_outputs is not None:
            ema = torch.cat([output.view(batch_size, 2, -1) for output in ema_outputs], dim=2)
            ema = ema.permute(0, 2, 1).contiguous()
            if ema.shape[:2] != pred_scores.shape[:2]:
                raise RuntimeError("EMA fertility and standard detection grids are not aligned")
        return raw[..., :2], raw[..., 2:], ema

    def conditional_classification_losses(
        self, fertility_logits, subtype_logits, target_scores, target_scores_sum
    ):
        """Compute explicit fertility BCE and class-balanced conditional sterile-subtype CE."""
        fertile_targets = target_scores[..., self.hierarchy_fertile_class]
        sterile_targets = target_scores[..., self.hierarchy_sterile_classes].amax(dim=-1)
        fertility_targets = torch.stack((fertile_targets, sterile_targets), dim=-1).to(fertility_logits.dtype)
        fertility_loss = self.bce(fertility_logits, fertility_targets).sum() / target_scores_sum

        sterile_scores = target_scores[..., self.hierarchy_sterile_classes]
        sterile_quality, subtype_target = sterile_scores.max(dim=-1)
        sterile_mask = sterile_quality > 0
        if not sterile_mask.any():
            subtype_loss = subtype_logits.sum() * 0.0
        else:
            labels = subtype_target[sterile_mask].long()
            ce = F.cross_entropy(subtype_logits.float()[sterile_mask], labels, reduction="none")
            sample_weights = self.conditional_subtype_weights[labels] * sterile_quality[sterile_mask].float()
            subtype_loss = (ce * sample_weights).sum() / sterile_quality[sterile_mask].sum().clamp_min(1.0)
        return fertility_loss, subtype_loss

    def conditional_ema_distillation_loss(self, fertility_logits, teacher_logits, target_scores, fg_mask):
        """Distill reliable EMA fertility predictions using fully continuous sample weights."""
        if teacher_logits is None or not fg_mask.any() or self.conditional_kd_gain == 0.0:
            return fertility_logits.sum() * 0.0, 0.0

        epoch = int(getattr(self.head, "current_epoch", 0))
        progress = max(0.0, min(1.0, (epoch - self.conditional_kd_start_epoch) / self.conditional_kd_ramp_epochs))
        effective_gain = self.conditional_kd_gain * progress
        if effective_gain == 0.0:
            return fertility_logits.sum() * 0.0, 0.0

        teacher_logits = teacher_logits.float().detach()
        student_logits = fertility_logits.float()
        temperature = self.conditional_kd_temperature
        teacher_soft = F.softmax(teacher_logits / temperature, dim=-1)
        student_log_soft = F.log_softmax(student_logits / temperature, dim=-1)
        kl = F.kl_div(student_log_soft, teacher_soft, reduction="none").sum(dim=-1) * (temperature**2)

        teacher_probability = F.softmax(teacher_logits, dim=-1)
        student_probability = F.softmax(student_logits, dim=-1)
        confidence = teacher_probability.amax(dim=-1)
        entropy = -(teacher_probability * teacher_probability.clamp_min(1e-8).log()).sum(dim=-1)
        reliability = (1.0 - entropy / math.log(2.0)).clamp(0.0, 1.0)
        difficulty = (1.0 - (student_probability[..., 0] - student_probability[..., 1]).abs()).clamp(0.0, 1.0)
        quality = target_scores.sum(dim=-1).float()
        weights = (
            quality
            * confidence.pow(self.conditional_confidence_power)
            * reliability.pow(self.conditional_entropy_power)
            * difficulty.pow(self.conditional_difficulty_power)
        )
        selected_weights = weights[fg_mask]
        loss = (kl[fg_mask] * selected_weights).sum() / selected_weights.sum().clamp_min(1e-8)
        return loss, effective_gain

    def preprocess(self, targets, batch_size, scale_tensor):
        """Preprocesses the target counts and matches with the input batch size to output a tensor."""
        nl, ne = targets.shape
        if nl == 0:
            out = torch.zeros(batch_size, 0, ne - 1, device=self.device)
        else:
            i = targets[:, 0]  # image index
            _, counts = i.unique(return_counts=True)
            counts = counts.to(dtype=torch.int32)
            out = torch.zeros(batch_size, counts.max(), ne - 1, device=self.device)
            for j in range(batch_size):
                matches = i == j
                if n := matches.sum():
                    out[j, :n] = targets[matches, 1:]
            out[..., 1:5] = xywh2xyxy(out[..., 1:5].mul_(scale_tensor))
        return out

    def bbox_decode(self, anchor_points, pred_dist):
        """Decode predicted object bounding box coordinates from anchor points and distribution."""
        if self.use_dfl:
            b, a, c = pred_dist.shape  # batch, anchors, channels
            pred_dist = pred_dist.view(b, a, 4, c // 4).softmax(3).matmul(self.proj.type(pred_dist.dtype))
            # pred_dist = pred_dist.view(b, a, c // 4, 4).transpose(2,3).softmax(3).matmul(self.proj.type(pred_dist.dtype))
            # pred_dist = (pred_dist.view(b, a, c // 4, 4).softmax(2) * self.proj.type(pred_dist.dtype).view(1, 1, -1, 1)).sum(2)
        return dist2bbox(pred_dist, anchor_points, xywh=False)

    def __call__(self, preds, batch):
        """Calculate the sum of the loss for box, cls and dfl multiplied by batch size."""
        loss = torch.zeros(3, device=self.device)  # box, cls, dfl
        feats = preds[1] if isinstance(preds, tuple) else preds
        pred_distri, pred_scores = torch.cat([xi.view(feats[0].shape[0], self.no, -1) for xi in feats], 2).split(
            (self.reg_max * 4, self.nc), 1
        )

        pred_scores = pred_scores.permute(0, 2, 1).contiguous()
        pred_distri = pred_distri.permute(0, 2, 1).contiguous()

        dtype = pred_scores.dtype
        batch_size = pred_scores.shape[0]
        imgsz = torch.tensor(feats[0].shape[2:], device=self.device, dtype=dtype) * self.stride[0]  # image size (h,w)
        anchor_points, stride_tensor = make_anchors(feats, self.stride, 0.5)

        # Targets
        targets = torch.cat((batch["batch_idx"].view(-1, 1), batch["cls"].view(-1, 1), batch["bboxes"]), 1)
        targets = self.preprocess(targets.to(self.device), batch_size, scale_tensor=imgsz[[1, 0, 1, 0]])
        gt_labels, gt_bboxes = targets.split((1, 4), 2)  # cls, xyxy
        mask_gt = gt_bboxes.sum(2, keepdim=True).gt_(0.0)

        # Pboxes
        pred_bboxes = self.bbox_decode(anchor_points, pred_distri)  # xyxy, (b, h*w, 4)
        # dfl_conf = pred_distri.view(batch_size, -1, 4, self.reg_max).detach().softmax(-1)
        # dfl_conf = (dfl_conf.amax(-1).mean(-1) + dfl_conf.amax(-1).amin(-1)) / 2

        _, target_bboxes, target_scores, fg_mask, target_gt_idx = self.assigner(
            # pred_scores.detach().sigmoid() * 0.8 + dfl_conf.unsqueeze(-1) * 0.2,
            pred_scores.detach().sigmoid(),
            (pred_bboxes.detach() * stride_tensor).type(gt_bboxes.dtype),
            anchor_points * stride_tensor,
            gt_labels,
            gt_bboxes,
            mask_gt,
        )

        target_scores_sum = max(target_scores.sum(), 1)

        positive_weights = None
        if self.saw_enabled:
            positive_weights, raw_saw_weights, matched_area = self.saw.build(
                gt_bboxes, imgsz, target_gt_idx, fg_mask, target_scores
            )
            self.saw_last_diagnostics = self.saw.diagnostics(
                positive_weights, raw_saw_weights, matched_area, fg_mask, target_scores
            )

        # Cls loss. SAW touches only quality-positive class entries; all negative entries are unchanged.
        classification_elements = self.bce(pred_scores, target_scores.to(dtype))
        unweighted_classification = classification_elements.sum() / target_scores_sum
        if positive_weights is None or not self.saw_apply_classification:
            loss[1] = unweighted_classification
        else:
            element_weights = torch.ones_like(classification_elements)
            element_weights = torch.where(
                target_scores.gt(0), positive_weights.unsqueeze(-1).to(element_weights.dtype), element_weights
            )
            loss[1] = (classification_elements * element_weights).sum() / target_scores_sum
        if self.saw_enabled:
            self.saw_last_diagnostics.update(
                {
                    "classification_loss_before": float(unweighted_classification.detach()),
                    "classification_loss_after": float(loss[1].detach()),
                    "saw_on_fad": False,
                    "saw_apply_classification": self.saw_apply_classification,
                    "saw_apply_localization": self.saw_apply_localization,
                }
            )
        if self.p3_bg_enabled:
            epoch = int(getattr(self.head, "current_epoch", 0))
            progress = max(0.0, min(1.0, (epoch - self.p3_bg_start_epoch) / self.p3_bg_ramp_epochs))
            effective_gain = self.p3_bg_gain * progress
            p3_anchor_count = int(feats[0].shape[2] * feats[0].shape[3])
            if effective_gain > 0.0:
                p3_background_loss = self.p3_bg_loss(
                    pred_scores, fg_mask, mask_gt, p3_anchor_count
                )
                loss[1] += effective_gain * p3_background_loss
                self.p3_bg_last_diagnostics = dict(self.p3_bg_loss.last_diagnostics)
            else:
                self.p3_bg_last_diagnostics = {
                    "p3_bg_active_images": 0,
                    "p3_bg_background_count": int((~fg_mask[:, :p3_anchor_count]).sum().item()),
                    "p3_bg_selected_count": 0,
                    "p3_bg_selected_probability_mean": 0.0,
                    "p3_bg_selected_probability_max": 0.0,
                    "p3_bg_raw_loss": 0.0,
                }
            self.p3_bg_last_diagnostics.update(
                {
                    "p3_bg_schedule": progress,
                    "p3_bg_effective_gain": effective_gain,
                }
            )
        if self.dafps_enabled:
            epoch = int(getattr(self.head, "current_epoch", 0))
            progress = max(0.0, min(1.0, (epoch - self.dafps_start_epoch) / self.dafps_ramp_epochs))
            effective_gain = self.dafps_gain * progress
            if effective_gain > 0.0:
                dafps_loss = self.dafps_loss(
                    pred_scores,
                    pred_bboxes * stride_tensor,
                    gt_bboxes,
                    mask_gt,
                )
                loss[1] += effective_gain * dafps_loss
                self.dafps_last_diagnostics = dict(self.dafps_loss.last_diagnostics)
            else:
                self.dafps_last_diagnostics = {
                    "dafps_active_images": 0,
                    "dafps_candidate_count": 0,
                    "dafps_nms_survivor_count": 0,
                    "dafps_background_count": 0,
                    "dafps_background_probability_mean": 0.0,
                    "dafps_background_probability_max": 0.0,
                    "dafps_raw_loss": 0.0,
                }
            self.dafps_last_diagnostics.update(
                {
                    "dafps_schedule": progress,
                    "dafps_effective_gain": effective_gain,
                }
            )
        if self.hierarchy_gain:
            loss[1] += self.hierarchy_gain * self.hierarchy_classification_loss(
                pred_scores, target_scores, target_scores_sum
            )
        if self.rate_consistency_gain:
            loss[1] += self.rate_consistency_gain * self.fertility_rate_consistency_loss(
                pred_scores, target_scores, fg_mask, target_gt_idx, gt_labels, mask_gt
            )
        if (self.auxiliary_gain or self.distillation_gain) and self.head.aux_outputs is not None:
            auxiliary_loss, distillation_loss = self.fertility_auxiliary_losses(
                pred_scores, target_scores, target_scores_sum, fg_mask
            )
            loss[1] += self.auxiliary_gain * auxiliary_loss + self.distillation_gain * distillation_loss
        if self.conditional_enabled and self.head.hierarchy_outputs is not None:
            fertility_logits, subtype_logits, teacher_logits = self.conditional_raw_outputs(batch_size, pred_scores)
            fertility_loss, subtype_loss = self.conditional_classification_losses(
                fertility_logits, subtype_logits, target_scores, target_scores_sum
            )
            loss[1] += self.conditional_fertility_gain * fertility_loss
            loss[1] += self.conditional_subtype_gain * subtype_loss
            if self.conditional_mode == "auxiliary":
                fertile_logits = pred_scores[..., self.hierarchy_fertile_class]
                sterile_logits = self.logical_or_logits(pred_scores[..., self.hierarchy_sterile_classes])
                distillation_student = torch.stack((fertile_logits, sterile_logits), dim=-1)
            else:
                distillation_student = fertility_logits
            ema_loss, ema_gain = self.conditional_ema_distillation_loss(
                distillation_student, teacher_logits, target_scores, fg_mask
            )
            loss[1] += ema_gain * ema_loss

        # Bbox loss
        if fg_mask.sum():
            target_bboxes /= stride_tensor
            loss[0], loss[2] = self.bbox_loss(
                pred_distri,
                pred_bboxes,
                anchor_points,
                target_bboxes,
                target_scores,
                target_scores_sum,
                fg_mask,
                stride_tensor,
                positive_weights if self.saw_apply_localization else None,
            )
            if self.saw_enabled:
                self.saw_last_diagnostics.update(self.bbox_loss.last_saw_diagnostics)

        if self.saw_enabled and pred_scores.requires_grad:
            pred_scores.register_hook(
                lambda gradient: self.saw_last_diagnostics.__setitem__(
                    "classification_logit_gradient_norm", float(gradient.detach().float().norm())
                )
            )
        if self.saw_enabled and pred_distri.requires_grad:
            pred_distri.register_hook(
                lambda gradient: self.saw_last_diagnostics.__setitem__(
                    "distribution_logit_gradient_norm", float(gradient.detach().float().norm())
                )
            )

        loss[0] *= self.hyp.box  # box gain
        loss[1] *= self.hyp.cls  # cls gain
        loss[2] *= self.hyp.dfl  # dfl gain

        return loss.sum() * batch_size, loss.detach()  # loss(box, cls, dfl)


class v8SegmentationLoss(v8DetectionLoss):
    """Criterion class for computing training losses."""

    def __init__(self, model):  # model must be de-paralleled
        """Initializes the v8SegmentationLoss class, taking a de-paralleled model as argument."""
        super().__init__(model)
        self.overlap = model.args.overlap_mask

    def __call__(self, preds, batch):
        """Calculate and return the loss for the YOLO model."""
        loss = torch.zeros(4, device=self.device)  # box, cls, dfl
        feats, pred_masks, proto = preds if len(preds) == 3 else preds[1]
        batch_size, _, mask_h, mask_w = proto.shape  # batch size, number of masks, mask height, mask width
        pred_distri, pred_scores = torch.cat([xi.view(feats[0].shape[0], self.no, -1) for xi in feats], 2).split(
            (self.reg_max * 4, self.nc), 1
        )

        # B, grids, ..
        pred_scores = pred_scores.permute(0, 2, 1).contiguous()
        pred_distri = pred_distri.permute(0, 2, 1).contiguous()
        pred_masks = pred_masks.permute(0, 2, 1).contiguous()

        dtype = pred_scores.dtype
        imgsz = torch.tensor(feats[0].shape[2:], device=self.device, dtype=dtype) * self.stride[0]  # image size (h,w)
        anchor_points, stride_tensor = make_anchors(feats, self.stride, 0.5)

        # Targets
        try:
            batch_idx = batch["batch_idx"].view(-1, 1)
            targets = torch.cat((batch_idx, batch["cls"].view(-1, 1), batch["bboxes"]), 1)
            targets = self.preprocess(targets.to(self.device), batch_size, scale_tensor=imgsz[[1, 0, 1, 0]])
            gt_labels, gt_bboxes = targets.split((1, 4), 2)  # cls, xyxy
            mask_gt = gt_bboxes.sum(2, keepdim=True).gt_(0.0)
        except RuntimeError as e:
            raise TypeError(
                "ERROR ❌ segment dataset incorrectly formatted or not a segment dataset.\n"
                "This error can occur when incorrectly training a 'segment' model on a 'detect' dataset, "
                "i.e. 'yolo train model=yolov8n-seg.pt data=coco8.yaml'.\nVerify your dataset is a "
                "correctly formatted 'segment' dataset using 'data=coco8-seg.yaml' "
                "as an example.\nSee https://docs.ultralytics.com/datasets/segment/ for help."
            ) from e

        # Pboxes
        pred_bboxes = self.bbox_decode(anchor_points, pred_distri)  # xyxy, (b, h*w, 4)

        _, target_bboxes, target_scores, fg_mask, target_gt_idx = self.assigner(
            pred_scores.detach().sigmoid(),
            (pred_bboxes.detach() * stride_tensor).type(gt_bboxes.dtype),
            anchor_points * stride_tensor,
            gt_labels,
            gt_bboxes,
            mask_gt,
        )

        target_scores_sum = max(target_scores.sum(), 1)

        # Cls loss
        # loss[1] = self.varifocal_loss(pred_scores, target_scores, target_labels) / target_scores_sum  # VFL way
        loss[2] = self.bce(pred_scores, target_scores.to(dtype)).sum() / target_scores_sum  # BCE

        if fg_mask.sum():
            # Bbox loss
            loss[0], loss[3] = self.bbox_loss(
                pred_distri,
                pred_bboxes,
                anchor_points,
                target_bboxes / stride_tensor,
                target_scores,
                target_scores_sum,
                fg_mask,
            )
            # Masks loss
            masks = batch["masks"].to(self.device).float()
            if tuple(masks.shape[-2:]) != (mask_h, mask_w):  # downsample
                masks = F.interpolate(masks[None], (mask_h, mask_w), mode="nearest")[0]

            loss[1] = self.calculate_segmentation_loss(
                fg_mask, masks, target_gt_idx, target_bboxes, batch_idx, proto, pred_masks, imgsz, self.overlap
            )

        # WARNING: lines below prevent Multi-GPU DDP 'unused gradient' PyTorch errors, do not remove
        else:
            loss[1] += (proto * 0).sum() + (pred_masks * 0).sum()  # inf sums may lead to nan loss

        loss[0] *= self.hyp.box  # box gain
        loss[1] *= self.hyp.box  # seg gain
        loss[2] *= self.hyp.cls  # cls gain
        loss[3] *= self.hyp.dfl  # dfl gain

        return loss.sum() * batch_size, loss.detach()  # loss(box, cls, dfl)

    @staticmethod
    def single_mask_loss(
        gt_mask: torch.Tensor, pred: torch.Tensor, proto: torch.Tensor, xyxy: torch.Tensor, area: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute the instance segmentation loss for a single image.

        Args:
            gt_mask (torch.Tensor): Ground truth mask of shape (n, H, W), where n is the number of objects.
            pred (torch.Tensor): Predicted mask coefficients of shape (n, 32).
            proto (torch.Tensor): Prototype masks of shape (32, H, W).
            xyxy (torch.Tensor): Ground truth bounding boxes in xyxy format, normalized to [0, 1], of shape (n, 4).
            area (torch.Tensor): Area of each ground truth bounding box of shape (n,).

        Returns:
            (torch.Tensor): The calculated mask loss for a single image.

        Notes:
            The function uses the equation pred_mask = torch.einsum('in,nhw->ihw', pred, proto) to produce the
            predicted masks from the prototype masks and predicted mask coefficients.
        """
        pred_mask = torch.einsum("in,nhw->ihw", pred, proto)  # (n, 32) @ (32, 80, 80) -> (n, 80, 80)
        loss = F.binary_cross_entropy_with_logits(pred_mask, gt_mask, reduction="none")
        return (crop_mask(loss, xyxy).mean(dim=(1, 2)) / area).sum()

    def calculate_segmentation_loss(
        self,
        fg_mask: torch.Tensor,
        masks: torch.Tensor,
        target_gt_idx: torch.Tensor,
        target_bboxes: torch.Tensor,
        batch_idx: torch.Tensor,
        proto: torch.Tensor,
        pred_masks: torch.Tensor,
        imgsz: torch.Tensor,
        overlap: bool,
    ) -> torch.Tensor:
        """
        Calculate the loss for instance segmentation.

        Args:
            fg_mask (torch.Tensor): A binary tensor of shape (BS, N_anchors) indicating which anchors are positive.
            masks (torch.Tensor): Ground truth masks of shape (BS, H, W) if `overlap` is False, otherwise (BS, ?, H, W).
            target_gt_idx (torch.Tensor): Indexes of ground truth objects for each anchor of shape (BS, N_anchors).
            target_bboxes (torch.Tensor): Ground truth bounding boxes for each anchor of shape (BS, N_anchors, 4).
            batch_idx (torch.Tensor): Batch indices of shape (N_labels_in_batch, 1).
            proto (torch.Tensor): Prototype masks of shape (BS, 32, H, W).
            pred_masks (torch.Tensor): Predicted masks for each anchor of shape (BS, N_anchors, 32).
            imgsz (torch.Tensor): Size of the input image as a tensor of shape (2), i.e., (H, W).
            overlap (bool): Whether the masks in `masks` tensor overlap.

        Returns:
            (torch.Tensor): The calculated loss for instance segmentation.

        Notes:
            The batch loss can be computed for improved speed at higher memory usage.
            For example, pred_mask can be computed as follows:
                pred_mask = torch.einsum('in,nhw->ihw', pred, proto)  # (i, 32) @ (32, 160, 160) -> (i, 160, 160)
        """
        _, _, mask_h, mask_w = proto.shape
        loss = 0

        # Normalize to 0-1
        target_bboxes_normalized = target_bboxes / imgsz[[1, 0, 1, 0]]

        # Areas of target bboxes
        marea = xyxy2xywh(target_bboxes_normalized)[..., 2:].prod(2)

        # Normalize to mask size
        mxyxy = target_bboxes_normalized * torch.tensor([mask_w, mask_h, mask_w, mask_h], device=proto.device)

        for i, single_i in enumerate(zip(fg_mask, target_gt_idx, pred_masks, proto, mxyxy, marea, masks)):
            fg_mask_i, target_gt_idx_i, pred_masks_i, proto_i, mxyxy_i, marea_i, masks_i = single_i
            if fg_mask_i.any():
                mask_idx = target_gt_idx_i[fg_mask_i]
                if overlap:
                    gt_mask = masks_i == (mask_idx + 1).view(-1, 1, 1)
                    gt_mask = gt_mask.float()
                else:
                    gt_mask = masks[batch_idx.view(-1) == i][mask_idx]

                loss += self.single_mask_loss(
                    gt_mask, pred_masks_i[fg_mask_i], proto_i, mxyxy_i[fg_mask_i], marea_i[fg_mask_i]
                )

            # WARNING: lines below prevents Multi-GPU DDP 'unused gradient' PyTorch errors, do not remove
            else:
                loss += (proto * 0).sum() + (pred_masks * 0).sum()  # inf sums may lead to nan loss

        return loss / fg_mask.sum()


class v8PoseLoss(v8DetectionLoss):
    """Criterion class for computing training losses."""

    def __init__(self, model):  # model must be de-paralleled
        """Initializes v8PoseLoss with model, sets keypoint variables and declares a keypoint loss instance."""
        super().__init__(model)
        self.kpt_shape = model.model[-1].kpt_shape
        self.bce_pose = nn.BCEWithLogitsLoss()
        is_pose = self.kpt_shape == [17, 3]
        nkpt = self.kpt_shape[0]  # number of keypoints
        sigmas = torch.from_numpy(OKS_SIGMA).to(self.device) if is_pose else torch.ones(nkpt, device=self.device) / nkpt
        self.keypoint_loss = KeypointLoss(sigmas=sigmas)

    def __call__(self, preds, batch):
        """Calculate the total loss and detach it."""
        loss = torch.zeros(5, device=self.device)  # box, cls, dfl, kpt_location, kpt_visibility
        feats, pred_kpts = preds if isinstance(preds[0], list) else preds[1]
        pred_distri, pred_scores = torch.cat([xi.view(feats[0].shape[0], self.no, -1) for xi in feats], 2).split(
            (self.reg_max * 4, self.nc), 1
        )

        # B, grids, ..
        pred_scores = pred_scores.permute(0, 2, 1).contiguous()
        pred_distri = pred_distri.permute(0, 2, 1).contiguous()
        pred_kpts = pred_kpts.permute(0, 2, 1).contiguous()

        dtype = pred_scores.dtype
        imgsz = torch.tensor(feats[0].shape[2:], device=self.device, dtype=dtype) * self.stride[0]  # image size (h,w)
        anchor_points, stride_tensor = make_anchors(feats, self.stride, 0.5)

        # Targets
        batch_size = pred_scores.shape[0]
        batch_idx = batch["batch_idx"].view(-1, 1)
        targets = torch.cat((batch_idx, batch["cls"].view(-1, 1), batch["bboxes"]), 1)
        targets = self.preprocess(targets.to(self.device), batch_size, scale_tensor=imgsz[[1, 0, 1, 0]])
        gt_labels, gt_bboxes = targets.split((1, 4), 2)  # cls, xyxy
        mask_gt = gt_bboxes.sum(2, keepdim=True).gt_(0.0)

        # Pboxes
        pred_bboxes = self.bbox_decode(anchor_points, pred_distri)  # xyxy, (b, h*w, 4)
        pred_kpts = self.kpts_decode(anchor_points, pred_kpts.view(batch_size, -1, *self.kpt_shape))  # (b, h*w, 17, 3)

        _, target_bboxes, target_scores, fg_mask, target_gt_idx = self.assigner(
            pred_scores.detach().sigmoid(),
            (pred_bboxes.detach() * stride_tensor).type(gt_bboxes.dtype),
            anchor_points * stride_tensor,
            gt_labels,
            gt_bboxes,
            mask_gt,
        )

        target_scores_sum = max(target_scores.sum(), 1)

        # Cls loss
        # loss[1] = self.varifocal_loss(pred_scores, target_scores, target_labels) / target_scores_sum  # VFL way
        loss[3] = self.bce(pred_scores, target_scores.to(dtype)).sum() / target_scores_sum  # BCE

        # Bbox loss
        if fg_mask.sum():
            target_bboxes /= stride_tensor
            loss[0], loss[4] = self.bbox_loss(
                pred_distri, pred_bboxes, anchor_points, target_bboxes, target_scores, target_scores_sum, fg_mask
            )
            keypoints = batch["keypoints"].to(self.device).float().clone()
            keypoints[..., 0] *= imgsz[1]
            keypoints[..., 1] *= imgsz[0]

            loss[1], loss[2] = self.calculate_keypoints_loss(
                fg_mask, target_gt_idx, keypoints, batch_idx, stride_tensor, target_bboxes, pred_kpts
            )

        loss[0] *= self.hyp.box  # box gain
        loss[1] *= self.hyp.pose  # pose gain
        loss[2] *= self.hyp.kobj  # kobj gain
        loss[3] *= self.hyp.cls  # cls gain
        loss[4] *= self.hyp.dfl  # dfl gain

        return loss.sum() * batch_size, loss.detach()  # loss(box, cls, dfl)

    @staticmethod
    def kpts_decode(anchor_points, pred_kpts):
        """Decodes predicted keypoints to image coordinates."""
        y = pred_kpts.clone()
        y[..., :2] *= 2.0
        y[..., 0] += anchor_points[:, [0]] - 0.5
        y[..., 1] += anchor_points[:, [1]] - 0.5
        return y

    def calculate_keypoints_loss(
        self, masks, target_gt_idx, keypoints, batch_idx, stride_tensor, target_bboxes, pred_kpts
    ):
        """
        Calculate the keypoints loss for the model.

        This function calculates the keypoints loss and keypoints object loss for a given batch. The keypoints loss is
        based on the difference between the predicted keypoints and ground truth keypoints. The keypoints object loss is
        a binary classification loss that classifies whether a keypoint is present or not.

        Args:
            masks (torch.Tensor): Binary mask tensor indicating object presence, shape (BS, N_anchors).
            target_gt_idx (torch.Tensor): Index tensor mapping anchors to ground truth objects, shape (BS, N_anchors).
            keypoints (torch.Tensor): Ground truth keypoints, shape (N_kpts_in_batch, N_kpts_per_object, kpts_dim).
            batch_idx (torch.Tensor): Batch index tensor for keypoints, shape (N_kpts_in_batch, 1).
            stride_tensor (torch.Tensor): Stride tensor for anchors, shape (N_anchors, 1).
            target_bboxes (torch.Tensor): Ground truth boxes in (x1, y1, x2, y2) format, shape (BS, N_anchors, 4).
            pred_kpts (torch.Tensor): Predicted keypoints, shape (BS, N_anchors, N_kpts_per_object, kpts_dim).

        Returns:
            kpts_loss (torch.Tensor): The keypoints loss.
            kpts_obj_loss (torch.Tensor): The keypoints object loss.
        """
        batch_idx = batch_idx.flatten()
        batch_size = len(masks)

        # Find the maximum number of keypoints in a single image
        max_kpts = torch.unique(batch_idx, return_counts=True)[1].max()

        # Create a tensor to hold batched keypoints
        batched_keypoints = torch.zeros(
            (batch_size, max_kpts, keypoints.shape[1], keypoints.shape[2]), device=keypoints.device
        )

        # TODO: any idea how to vectorize this?
        # Fill batched_keypoints with keypoints based on batch_idx
        for i in range(batch_size):
            keypoints_i = keypoints[batch_idx == i]
            batched_keypoints[i, : keypoints_i.shape[0]] = keypoints_i

        # Expand dimensions of target_gt_idx to match the shape of batched_keypoints
        target_gt_idx_expanded = target_gt_idx.unsqueeze(-1).unsqueeze(-1)

        # Use target_gt_idx_expanded to select keypoints from batched_keypoints
        selected_keypoints = batched_keypoints.gather(
            1, target_gt_idx_expanded.expand(-1, -1, keypoints.shape[1], keypoints.shape[2])
        )

        # Divide coordinates by stride
        selected_keypoints /= stride_tensor.view(1, -1, 1, 1)

        kpts_loss = 0
        kpts_obj_loss = 0

        if masks.any():
            gt_kpt = selected_keypoints[masks]
            area = xyxy2xywh(target_bboxes[masks])[:, 2:].prod(1, keepdim=True)
            pred_kpt = pred_kpts[masks]
            kpt_mask = gt_kpt[..., 2] != 0 if gt_kpt.shape[-1] == 3 else torch.full_like(gt_kpt[..., 0], True)
            kpts_loss = self.keypoint_loss(pred_kpt, gt_kpt, kpt_mask, area)  # pose loss

            if pred_kpt.shape[-1] == 3:
                kpts_obj_loss = self.bce_pose(pred_kpt[..., 2], kpt_mask.float())  # keypoint obj loss

        return kpts_loss, kpts_obj_loss


class v8ClassificationLoss:
    """Criterion class for computing training losses."""

    def __call__(self, preds, batch):
        """Compute the classification loss between predictions and true labels."""
        preds = preds[1] if isinstance(preds, (list, tuple)) else preds
        loss = F.cross_entropy(preds, batch["cls"], reduction="mean")
        loss_items = loss.detach()
        return loss, loss_items


class v8OBBLoss(v8DetectionLoss):
    """Calculates losses for object detection, classification, and box distribution in rotated YOLO models."""

    def __init__(self, model):
        """Initializes v8OBBLoss with model, assigner, and rotated bbox loss; note model must be de-paralleled."""
        super().__init__(model)
        self.assigner = RotatedTaskAlignedAssigner(topk=10, num_classes=self.nc, alpha=0.5, beta=6.0)
        self.bbox_loss = RotatedBboxLoss(self.reg_max).to(self.device)

    def preprocess(self, targets, batch_size, scale_tensor):
        """Preprocesses the target counts and matches with the input batch size to output a tensor."""
        if targets.shape[0] == 0:
            out = torch.zeros(batch_size, 0, 6, device=self.device)
        else:
            i = targets[:, 0]  # image index
            _, counts = i.unique(return_counts=True)
            counts = counts.to(dtype=torch.int32)
            out = torch.zeros(batch_size, counts.max(), 6, device=self.device)
            for j in range(batch_size):
                matches = i == j
                if n := matches.sum():
                    bboxes = targets[matches, 2:]
                    bboxes[..., :4].mul_(scale_tensor)
                    out[j, :n] = torch.cat([targets[matches, 1:2], bboxes], dim=-1)
        return out

    def __call__(self, preds, batch):
        """Calculate and return the loss for the YOLO model."""
        loss = torch.zeros(3, device=self.device)  # box, cls, dfl
        feats, pred_angle = preds if isinstance(preds[0], list) else preds[1]
        batch_size = pred_angle.shape[0]  # batch size, number of masks, mask height, mask width
        pred_distri, pred_scores = torch.cat([xi.view(feats[0].shape[0], self.no, -1) for xi in feats], 2).split(
            (self.reg_max * 4, self.nc), 1
        )

        # b, grids, ..
        pred_scores = pred_scores.permute(0, 2, 1).contiguous()
        pred_distri = pred_distri.permute(0, 2, 1).contiguous()
        pred_angle = pred_angle.permute(0, 2, 1).contiguous()

        dtype = pred_scores.dtype
        imgsz = torch.tensor(feats[0].shape[2:], device=self.device, dtype=dtype) * self.stride[0]  # image size (h,w)
        anchor_points, stride_tensor = make_anchors(feats, self.stride, 0.5)

        # targets
        try:
            batch_idx = batch["batch_idx"].view(-1, 1)
            targets = torch.cat((batch_idx, batch["cls"].view(-1, 1), batch["bboxes"].view(-1, 5)), 1)
            rw, rh = targets[:, 4] * imgsz[0].item(), targets[:, 5] * imgsz[1].item()
            targets = targets[(rw >= 2) & (rh >= 2)]  # filter rboxes of tiny size to stabilize training
            targets = self.preprocess(targets.to(self.device), batch_size, scale_tensor=imgsz[[1, 0, 1, 0]])
            gt_labels, gt_bboxes = targets.split((1, 5), 2)  # cls, xywhr
            mask_gt = gt_bboxes.sum(2, keepdim=True).gt_(0.0)
        except RuntimeError as e:
            raise TypeError(
                "ERROR ❌ OBB dataset incorrectly formatted or not a OBB dataset.\n"
                "This error can occur when incorrectly training a 'OBB' model on a 'detect' dataset, "
                "i.e. 'yolo train model=yolov8n-obb.pt data=dota8.yaml'.\nVerify your dataset is a "
                "correctly formatted 'OBB' dataset using 'data=dota8.yaml' "
                "as an example.\nSee https://docs.ultralytics.com/datasets/obb/ for help."
            ) from e

        # Pboxes
        pred_bboxes = self.bbox_decode(anchor_points, pred_distri, pred_angle)  # xyxy, (b, h*w, 4)

        bboxes_for_assigner = pred_bboxes.clone().detach()
        # Only the first four elements need to be scaled
        bboxes_for_assigner[..., :4] *= stride_tensor
        _, target_bboxes, target_scores, fg_mask, _ = self.assigner(
            pred_scores.detach().sigmoid(),
            bboxes_for_assigner.type(gt_bboxes.dtype),
            anchor_points * stride_tensor,
            gt_labels,
            gt_bboxes,
            mask_gt,
        )

        target_scores_sum = max(target_scores.sum(), 1)

        # Cls loss
        # loss[1] = self.varifocal_loss(pred_scores, target_scores, target_labels) / target_scores_sum  # VFL way
        loss[1] = self.bce(pred_scores, target_scores.to(dtype)).sum() / target_scores_sum  # BCE

        # Bbox loss
        if fg_mask.sum():
            target_bboxes[..., :4] /= stride_tensor
            loss[0], loss[2] = self.bbox_loss(
                pred_distri, pred_bboxes, anchor_points, target_bboxes, target_scores, target_scores_sum, fg_mask
            )
        else:
            loss[0] += (pred_angle * 0).sum()

        loss[0] *= self.hyp.box  # box gain
        loss[1] *= self.hyp.cls  # cls gain
        loss[2] *= self.hyp.dfl  # dfl gain

        return loss.sum() * batch_size, loss.detach()  # loss(box, cls, dfl)

    def bbox_decode(self, anchor_points, pred_dist, pred_angle):
        """
        Decode predicted object bounding box coordinates from anchor points and distribution.

        Args:
            anchor_points (torch.Tensor): Anchor points, (h*w, 2).
            pred_dist (torch.Tensor): Predicted rotated distance, (bs, h*w, 4).
            pred_angle (torch.Tensor): Predicted angle, (bs, h*w, 1).

        Returns:
            (torch.Tensor): Predicted rotated bounding boxes with angles, (bs, h*w, 5).
        """
        if self.use_dfl:
            b, a, c = pred_dist.shape  # batch, anchors, channels
            pred_dist = pred_dist.view(b, a, 4, c // 4).softmax(3).matmul(self.proj.type(pred_dist.dtype))
        return torch.cat((dist2rbox(pred_dist, pred_angle, anchor_points), pred_angle), dim=-1)


class E2EDetectLoss:
    """Criterion class for computing training losses."""

    def __init__(self, model):
        """Initialize E2EDetectLoss with one-to-many and one-to-one detection losses using the provided model."""
        self.one2many = v8DetectionLoss(model, tal_topk=10)
        self.one2one = v8DetectionLoss(model, tal_topk=1)

    def __call__(self, preds, batch):
        """Calculate the sum of the loss for box, cls and dfl multiplied by batch size."""
        preds = preds[1] if isinstance(preds, tuple) else preds
        one2many = preds["one2many"]
        loss_one2many = self.one2many(one2many, batch)
        one2one = preds["one2one"]
        loss_one2one = self.one2one(one2one, batch)
        return loss_one2many[0] + loss_one2one[0], loss_one2many[1] + loss_one2one[1]
