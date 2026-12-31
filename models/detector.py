import math
import random
from typing import List
from collections import namedtuple

import torch
import torch.nn.functional as F
from torch import nn

from detectron2.layers import batched_nms
from detectron2.modeling import META_ARCH_REGISTRY, build_backbone, detector_postprocess

from detectron2.structures import Boxes, ImageList, Instances

from models.loss import SetCriterion, HungarianMatcher, NavCriterion
from models.head import DynamicHead, _nms_topk_indices, _pred_class_labels
from utils.box_ops import box_cxcywh_to_xyxy, box_xyxy_to_cxcywh
from utils.misc import nested_tensor_from_tensor_list
from detectron2.layers import ShapeSpec

__all__ = ["DiffusionDet"]

ModelPrediction = namedtuple('ModelPrediction', ['pred_noise', 'pred_x_start'])


def _pairwise_iou_xyxy(boxes_a, boxes_b):
    """IoU matrix for xyxy boxes; used only for detached coverage metrics."""
    with torch.no_grad():
        a = boxes_a.detach()
        b = boxes_b.detach()
        area_a = ((a[:, 2] - a[:, 0]).clamp(min=0) *
                  (a[:, 3] - a[:, 1]).clamp(min=0))
        area_b = ((b[:, 2] - b[:, 0]).clamp(min=0) *
                  (b[:, 3] - b[:, 1]).clamp(min=0))
        lt = torch.max(a[:, None, :2], b[None, :, :2])
        rb = torch.min(a[:, None, 2:], b[None, :, 2:])
        wh = (rb - lt).clamp(min=0)
        inter = wh[..., 0] * wh[..., 1]
        union = area_a[:, None] + area_b[None, :] - inter
        return inter / union.clamp(min=1e-6)


from models.imeanflow_action import ImprovedMeanFlowActionGenerator
    
@META_ARCH_REGISTRY.register()
class SparseRCNN(nn.Module):
    """
    Implement SparseRCNN
    """

    def __init__(self, args, cfg):
        super().__init__()

        self.args = args
        self.device = args.device_id

        self.in_features = cfg.MODEL.ROI_HEADS.IN_FEATURES
        self.num_classes = cfg.MODEL.SparseRCNN.NUM_CLASSES
        self.num_proposals = cfg.MODEL.SparseRCNN.NUM_PROPOSALS
        self.hidden_dim = cfg.MODEL.SparseRCNN.HIDDEN_DIM
        self.num_heads = cfg.MODEL.SparseRCNN.NUM_HEADS

        self.backbone_output_shape = {'res4': ShapeSpec(channels=cfg.MODEL.SparseRCNN.HIDDEN_DIM, height=None, width=None, stride=32)}

        # Build Proposals.
        self.init_proposal_features = nn.Embedding(self.num_proposals, self.hidden_dim)
        self.init_proposal_boxes = nn.Embedding(self.num_proposals, 4)
        nn.init.constant_(self.init_proposal_boxes.weight[:, :2], 0.5)
        nn.init.constant_(self.init_proposal_boxes.weight[:, 2:], 1.0)
    
        max_action_setp = args.max_action_len
        self.num_scenes = 4  # Number of motion intent modes
        self.use_flow_query = getattr(args, 'use_flow_query', True)
        self.action_history_len = max(1, getattr(args, 'action_history_len', 3))
        self.object_cond_topk = getattr(args, 'object_cond_topk', 60)
        self.object_cond_mask = getattr(args, 'object_cond_mask', True)

        self.flow_matching_query = ImprovedMeanFlowActionGenerator(
            hidden_dim=self.hidden_dim,
            condition_dim=self.hidden_dim,
            context_window=5,  # Use past 5 steps as context
        )

        self.cnf_loss = None  # Stores CNF loss during training (unused at inference)
        
        # Keep legacy action query embeddings for checkpoint compatibility
        self.use_legacy_action_query = True
        if self.use_legacy_action_query:
            self.init_proposal_actions = nn.Embedding(max_action_setp, 4)
            self.init_actions_features = nn.Embedding(max_action_setp, self.hidden_dim)
            nn.init.constant_(self.init_proposal_actions.weight[:, :2], 1.0)
            nn.init.constant_(self.init_proposal_actions.weight[:, 2:], 0.)

        # Build Dynamic Head.
        self.head = DynamicHead(cfg=cfg, roi_input_shape=self.backbone_output_shape)

        # Loss parameters:
        class_weight = cfg.MODEL.SparseRCNN.CLASS_WEIGHT
        giou_weight = cfg.MODEL.SparseRCNN.GIOU_WEIGHT
        l1_weight = cfg.MODEL.SparseRCNN.L1_WEIGHT
        no_object_weight = cfg.MODEL.SparseRCNN.NO_OBJECT_WEIGHT
        self.deep_supervision = cfg.MODEL.SparseRCNN.DEEP_SUPERVISION
        self.use_focal = cfg.MODEL.SparseRCNN.USE_FOCAL

        # Build Criterion.
        matcher = HungarianMatcher(cfg=cfg,
                                   cost_class=class_weight, 
                                   cost_bbox=l1_weight, 
                                   cost_giou=giou_weight,
                                   use_focal=self.use_focal)
        weight_dict = {"loss_ce": class_weight, "loss_bbox": l1_weight, "loss_giou": giou_weight}
        if self.deep_supervision:
            aux_weight_dict = {}
            for i in range(self.num_heads - 1):
                aux_weight_dict.update({k + f"_{i}": v for k, v in weight_dict.items()})
            weight_dict.update(aux_weight_dict)
        
        self.criterion_nav = NavCriterion(args)
        losses = ["labels", "boxes"]

        self.criterion = SetCriterion(cfg=cfg,
                                      num_classes=self.num_classes,
                                      matcher=matcher,
                                      weight_dict=weight_dict,
                                      eos_coef=no_object_weight,
                                      losses=losses,
                                      use_focal=self.use_focal)

        pixel_mean = torch.Tensor(cfg.MODEL.PIXEL_MEAN).to(self.device).view(3, 1, 1)
        pixel_std = torch.Tensor(cfg.MODEL.PIXEL_STD).to(self.device).view(3, 1, 1)
        self.normalizer = lambda x: (x - pixel_mean) / pixel_std
        self.to(self.device)


    def forward_joint(self, **inputs):
        """Joint decoder forward for detection, segmentation and action.

        All enabled task queries are concatenated and refined by a single
        decoder pass. Detection and segmentation are task-isolated, while the
        action history block is causal and every action query can attend to all
        perception queries.
        """
        directions = inputs['directions']
        frames = inputs['frames']
        pos = inputs['pos']
        lenths = inputs['lenths']
        lang = inputs['lang']
        lang_mask = inputs.get('lang_mask')
        timestep = inputs['timestep']
        batched_inputs = inputs['batch_inputs']
        do_postprocess = inputs['do_postprocess']
        current_nav_target = inputs['target'][-1]
        current_nav_gt_progress = inputs['gt_progress'][-1]
        use_detect = inputs['use_detect']
        object_cond_topk = inputs.get('object_cond_topk') or self.object_cond_topk

        emb_frames = torch.cat(frames, dim=1)
        emb_directions = torch.stack(directions, dim=1)
        multimodal_feature = torch.cat([lang, emb_frames, emb_directions], dim=1)
        features = batched_inputs['features']
        images_whwh = batched_inputs['images_whwh']
        bs = len(features[0])

        proposal_boxes = self.init_proposal_boxes.weight.clone()
        proposal_boxes = box_cxcywh_to_xyxy(proposal_boxes)
        proposal_boxes = proposal_boxes[None] * images_whwh[:, None, :]
        det_features = self.init_proposal_features.weight

        # Action queries: current query plus the last `action_history_len`
        # history queries, ordered oldest -> newest.
        action_len = timestep + 1
        window = max(1, min(action_len, self.action_history_len))
        fm_loss = None
        if self.use_flow_query:
            init_queries = self.init_actions_features.weight[0].unsqueeze(0).repeat(bs, 1, 1).squeeze(1)
            multimodal_info = [lang, emb_frames, emb_directions]
            if self.training:
                target_queries = self.init_actions_features.weight[:action_len].unsqueeze(0).repeat(bs, 1, 1)
                current_query, fm_loss = self.flow_matching_query(
                    init_query=init_queries,
                    multimodal_info=multimodal_info,
                    timestep=timestep,
                    mode='train',
                    target_queries=target_queries,
                )
                action_queries = target_queries[:, -window:]
            else:
                all_queries, _ = self.flow_matching_query(
                    init_query=init_queries,
                    multimodal_info=multimodal_info,
                    timestep=timestep,
                    mode='sample',
                    return_history=True,
                )
                current_query = all_queries[:, -1]
                action_queries = all_queries[:, -window:]
        else:
            # static action query
            # dynamic action query
            start = max(0, action_len - window)
            action_queries = self.init_actions_features.weight[start:action_len].unsqueeze(0).repeat(bs, 1, 1)
            current_query = action_queries[:, -1]

        action_priors = torch.zeros(bs, window, 4, device=features[0].device,
                                    dtype=features[0].dtype)

        outputs_class, outputs_coord, outputs_action = self.head.forward_joint(
            self.args.use_detect, multimodal_feature, features,
            proposal_boxes, det_features, action_queries,
            action_priors=action_priors,
            lang=lang,
            lang_mask=lang_mask,
            object_cond_topk=object_cond_topk,
            object_cond_mask=self.object_cond_mask,
        )

        action_output = outputs_action[-1][:, -1]

        if self.training:
            total_loss = 0
            if use_detect:
                gt_instances = batched_inputs['instances']
                targets = self.prepare_targets(gt_instances)
                output = {'pred_logits': outputs_class[-1], 'pred_boxes': outputs_coord[-1]}
                if self.deep_supervision:
                    output['aux_outputs'] = [
                        {'pred_logits': a, 'pred_boxes': b}
                        for a, b in zip(outputs_class[:-1], outputs_coord[:-1])
                    ]
                loss_dict = self.criterion(output, targets)
                weight_dict = self.criterion.weight_dict
                for k in loss_dict.keys():
                    if k in weight_dict:
                        loss_dict[k] *= weight_dict[k]
                    total_loss += loss_dict[k]
                sel_loss = self._object_cond_selection_loss(
                    outputs_class, outputs_coord, targets,
                    batched_inputs.get('des_object_ids'), lang, lang_mask,
                    object_cond_topk)
                if sel_loss is not None:
                    total_loss = total_loss + sel_loss

            navigation_loss = self.criterion_nav(
                outputs_action, current_nav_target, current_nav_gt_progress)
            if fm_loss is not None:
                navigation_loss = navigation_loss + fm_loss * 100

            return navigation_loss, total_loss, action_output

        detect_results = None
        if use_detect:
            output = {'pred_logits': outputs_class[-1], 'pred_boxes': outputs_coord[-1]}
            image_sizes = [x[:2].detach().cpu().numpy().tolist() for x in images_whwh]
            results = self.inference(output['pred_logits'], output['pred_boxes'], image_sizes)
            if do_postprocess:
                processed_results = []
                for results_per_image, image_size in zip(results, image_sizes):
                    height = int(image_size[0])
                    width = int(image_size[1])
                    r = detector_postprocess(results_per_image, height, width)
                    processed_results.append({'instances': r})
                detect_results = processed_results
            else:
                detect_results = results

        return None, detect_results, action_output


    def _object_cond_selection_loss(self, outputs_class, outputs_coord, targets,
                                    des_object_ids, lang, lang_mask, object_cond_topk=None):
        """Rank target queries above distractors and record top-k selection metrics."""
        self.last_obj_sel_stats = None
        weight = float(getattr(self.args, 'object_cond_sel_loss_weight', 0.0))
        if not self.object_cond_mask or des_object_ids is None:
            return None

        device = outputs_class.device
        des_object_ids = des_object_ids.to(device)
        layer_logits = outputs_class if outputs_class.dim() == 4 else outputs_class.unsqueeze(0)
        layer_boxes = outputs_coord if outputs_coord.dim() == 4 else outputs_coord.unsqueeze(0)

        # Reuse the same final-layer Hungarian assignment that trains the detector.
        final_output = {'pred_logits': layer_logits[-1], 'pred_boxes': outputs_coord[-1]}
        indices = self.criterion.matcher(final_output, targets)

        lang_relevance = self.head.action_head_series[0]._language_relevance
        losses = []
        margin = float(getattr(self.args, 'object_cond_sel_margin', 0.1))

        stats = {'n': 0, 'topk_hit': 0, 'topk_pos': 0,
                 'margin_sum': 0.0, 'pos_score_sum': 0.0,
                 'neg_score_sum': 0.0, 'loss_sum': 0.0,
                 'cov_hit': 0, 'cov_total': 0}
        for class_logits, pred_boxes in zip(layer_logits, layer_boxes):
            if self.head.use_focal:
                conf = class_logits.sigmoid().max(dim=-1).values
            else:
                conf = class_logits.softmax(dim=-1)[..., :-1].max(dim=-1).values
            rel = lang_relevance(class_logits, lang, lang_mask, self.head.use_focal)
            score = conf * rel
            k = max(1, min(int(object_cond_topk or self.object_cond_topk), score.shape[1]))
            labels_all = _pred_class_labels(class_logits, self.head.use_focal)
            selected_nms_all = _nms_topk_indices(score, pred_boxes, labels_all, k)

            sample_losses = []
            for b in range(score.shape[0]):
                is_pos = torch.zeros(score.shape[1], dtype=torch.bool, device=device)
                gt_cls = targets[b]['labels'].to(device)
                src_q, tgt_q = indices[b][0].to(device), indices[b][1].to(device)
                is_pos.scatter_(0, src_q[gt_cls[tgt_q] == des_object_ids[b]], True)
                if not is_pos.any():
                    continue
                pos_score = score[b][is_pos]
                neg_score = score[b][~is_pos]
                if neg_score.numel() == 0:
                    continue
                sample_losses.append(
                    torch.relu(neg_score.max() - pos_score + margin).mean())

                target_mask = gt_cls == des_object_ids[b]
                if target_mask.any():
                    gt_boxes = targets[b]['boxes_xyxy'][target_mask].to(device)
                    sel_boxes = pred_boxes[b][selected_nms_all[b]]
                    ious = _pairwise_iou_xyxy(gt_boxes, sel_boxes)
                    covered = (ious.max(dim=1).values >= 0.5).sum().item()
                    stats['cov_hit'] += int(covered)
                    stats['cov_total'] += int(target_mask.sum().item())

                with torch.no_grad():
                    selected = score[b].topk(k, dim=-1).indices
                    stats['topk_hit'] += int(is_pos[selected].sum().item())
                    stats['topk_pos'] += int(is_pos.sum().item())
                    stats['margin_sum'] += float(
                        (pos_score.detach() - neg_score.max().detach()).mean().item())
                    stats['pos_score_sum'] += float(pos_score.detach().mean().item())
                    stats['neg_score_sum'] += float(neg_score.detach().mean().item())
                    stats['n'] += 1

            if sample_losses:
                layer_loss = torch.stack(sample_losses).mean()
                losses.append(layer_loss)
                stats['loss_sum'] += float(layer_loss.detach().item()) * len(sample_losses)

        if stats['n'] == 0:
            return None

        self.last_obj_sel_stats = {
            'n': stats['n'],
            'topk_hit': stats['topk_hit'],
            'topk_pos': stats['topk_pos'],
            'margin_sum': stats['margin_sum'],
            'pos_score_sum': stats['pos_score_sum'],
            'neg_score_sum': stats['neg_score_sum'],
            'loss_sum': stats['loss_sum'],
            'cov_hit': stats['cov_hit'],
            'cov_total': stats['cov_total'],
            'k': k,
        }
        if weight <= 0 or not losses:
            return None
        return torch.stack(losses).mean() * weight


    def prepare_targets(self, targets):
        new_targets = []
        for targets_per_image in targets:
            target = {}
            h, w = targets_per_image.image_size
            image_size_xyxy = torch.as_tensor([w, h, w, h], dtype=torch.float, device=self.device)
            gt_classes = targets_per_image.gt_classes
            gt_boxes = targets_per_image.gt_boxes.tensor / image_size_xyxy
            gt_boxes = box_xyxy_to_cxcywh(gt_boxes)
            target["labels"] = gt_classes.to(self.device)
            target["boxes"] = gt_boxes.to(self.device)
            target["boxes_xyxy"] = targets_per_image.gt_boxes.tensor.to(self.device)
            target["image_size_xyxy"] = image_size_xyxy.to(self.device)
            image_size_xyxy_tgt = image_size_xyxy.unsqueeze(0).repeat(len(gt_boxes), 1)
            target["image_size_xyxy_tgt"] = image_size_xyxy_tgt.to(self.device)
            target["area"] = targets_per_image.gt_boxes.area().to(self.device)
            new_targets.append(target)

        return new_targets

    def inference(self, box_cls, box_pred, image_sizes):
        """
        Arguments:
            box_cls (Tensor): tensor of shape (batch_size, num_proposals, K).
                The tensor predicts the classification probability for each proposal.
            box_pred (Tensor): tensors of shape (batch_size, num_proposals, 4).
                The tensor predicts 4-vector (x,y,w,h) box
                regression values for every proposal
            image_sizes (List[torch.Size]): the input image sizes

        Returns:
            results (List[Instances]): a list of #images elements.
        """
        assert len(box_cls) == len(image_sizes)
        results = []

        if self.use_focal:
            scores = torch.sigmoid(box_cls)
            labels = torch.arange(self.num_classes, device=self.device).\
                     unsqueeze(0).repeat(self.num_proposals, 1).flatten(0, 1)

            for i, (scores_per_image, box_pred_per_image, image_size) in enumerate(zip(
                    scores, box_pred, image_sizes
            )):
                result = Instances(image_size)
                scores_per_image, topk_indices = scores_per_image.flatten(0, 1).topk(self.num_proposals, sorted=False)
                labels_per_image = labels[topk_indices]
                box_pred_per_image = box_pred_per_image.view(-1, 1, 4).repeat(1, self.num_classes, 1).view(-1, 4)
                box_pred_per_image = box_pred_per_image[topk_indices]

                result.pred_boxes = Boxes(box_pred_per_image)
                result.scores = scores_per_image
                result.pred_classes = labels_per_image
                results.append(result)

        else:
            # For each box we assign the best class or the second best if the best on is `no_object`.
            scores, labels = F.softmax(box_cls, dim=-1)[:, :, :-1].max(-1)

            for i, (scores_per_image, labels_per_image, box_pred_per_image, image_size) in enumerate(zip(
                scores, labels, box_pred, image_sizes
            )):
                result = Instances(image_size)
                result.pred_boxes = Boxes(box_pred_per_image)
                result.scores = scores_per_image
                result.pred_classes = labels_per_image
                results.append(result)

        return results

    def preprocess_image(self, batched_inputs):
        """
        Normalize, pad and batch the input images.
        """
        images = [self.normalizer(x["image"].to(self.device)) for x in batched_inputs]
        images = ImageList.from_tensors(images, self.size_divisibility)

        images_whwh = list()
        for bi in batched_inputs:
            h, w = bi["image"].shape[-2:]
            images_whwh.append(torch.tensor([w, h, w, h], dtype=torch.float32, device=self.device))
        images_whwh = torch.stack(images_whwh)

        return images, images_whwh
