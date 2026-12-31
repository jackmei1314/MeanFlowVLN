import copy
import math
from typing import Optional, List

import torch
from torch import nn, Tensor
import torch.nn.functional as F

from detectron2.modeling.poolers import ROIPooler, cat
from detectron2.structures import Boxes
from detectron2.layers import batched_nms
from models.transformer import Qwen2_5_VLSdpaAttention_QKV, TransformerEncoderLayer, TransformerDecoderLayer

_DEFAULT_SCALE_CLAMP = math.log(100000.0 / 16)


def _build_joint_mask(groups, device, dtype):
    """Build an additive query mask for joint multi-task decoding.

    ``groups`` is an ordered list of ``(name, size)`` where ``name`` is one of
    ``det`` / ``seg`` / ``act``. The returned mask has shape ``[1, 1, Q, Q]``:
    0 means allowed and a large negative value means blocked. Detection and
    segmentation queries stay inside their own group, while action queries are
    global consumers and follow a causal mask over their own history.
    """
    total = sum(size for _, size in groups)
    mask = torch.zeros(1, 1, total, total, device=device, dtype=dtype)
    blocked = -1e4

    offsets = []
    start = 0
    for _, size in groups:
        offsets.append(start)
        start += size

    act_idx = next(i for i, (name, _) in enumerate(groups) if name == 'act')
    act_start, act_size = offsets[act_idx], groups[act_idx][1]

    for i, (name_i, size_i) in enumerate(groups):
        if i == act_idx:
            continue
        for j, (_, size_j) in enumerate(groups):
            if i == j:
                continue
            mask[:, :, offsets[i]:offsets[i] + size_i,
                 offsets[j]:offsets[j] + size_j] = blocked

    # Within the action block, newer queries may attend to older ones only.
    triu = torch.triu(torch.ones(act_size, act_size, device=device, dtype=dtype),
                      diagonal=1) * blocked
    mask[:, :, act_start:act_start + act_size, act_start:act_start + act_size] = triu
    return mask


_OBJECT_COND_NMS_IOU = 0.5


def _pred_class_labels(class_logits, use_focal):
    if use_focal:
        return class_logits.sigmoid().argmax(dim=-1)
    return class_logits.softmax(dim=-1)[:, :, :-1].argmax(dim=-1)


def _nms_topk_indices(scores, boxes, labels, k, iou_threshold=_OBJECT_COND_NMS_IOU):
    """Class-aware NMS on decoded boxes, then top-k by score, padded to k."""
    B, N = scores.shape
    k = min(int(k), N)
    scores = scores.detach().float()
    boxes = boxes.detach().float()
    labels = labels.detach().long()

    all_indices = []
    for i in range(B):
        keep = batched_nms(boxes[i], scores[i], labels[i], iou_threshold)
        keep = keep[scores[i][keep].argsort(descending=True)]
        if keep.numel() >= k:
            all_indices.append(keep[:k])
            continue
        unused = torch.ones(N, dtype=torch.bool, device=scores.device)
        unused[keep] = False
        fill_scores = scores[i].masked_fill(~unused, -float('inf'))
        fill = fill_scores.topk(k - keep.numel()).indices
        all_indices.append(torch.cat([keep, fill]))
    return torch.stack(all_indices, dim=0)


class DynamicHead(nn.Module):

    def __init__(self, cfg, roi_input_shape):
        super().__init__()

        # Build RoI.
        box_pooler = self._init_box_pooler(cfg, roi_input_shape)
        self.box_pooler = box_pooler
        
        # Build heads.
        num_classes = cfg.MODEL.SparseRCNN.NUM_CLASSES
        d_model = cfg.MODEL.SparseRCNN.HIDDEN_DIM
        dim_feedforward = cfg.MODEL.SparseRCNN.DIM_FEEDFORWARD
        nhead = cfg.MODEL.SparseRCNN.NHEADS
        dropout = cfg.MODEL.SparseRCNN.DROPOUT
        activation = cfg.MODEL.SparseRCNN.ACTIVATION
        num_heads = cfg.MODEL.SparseRCNN.NUM_HEADS

        rcnn_action_head = RCNNActionHead(cfg, d_model, num_classes, dim_feedforward, nhead, dropout, activation)        
        self.action_head_series = _get_clones(rcnn_action_head, num_heads)
        self.return_intermediate = cfg.MODEL.SparseRCNN.DEEP_SUPERVISION
        
        # Init parameters.
        self.use_focal = cfg.MODEL.SparseRCNN.USE_FOCAL
        self.num_classes = num_classes
        if self.use_focal:
            prior_prob = cfg.MODEL.SparseRCNN.PRIOR_PROB
            self.bias_value = -math.log((1 - prior_prob) / prior_prob)
        self._reset_parameters()

        # Zero-init task tokens so loading an old checkpoint and enabling the
        # joint path does not perturb queries with random task embeddings.
        for head in self.action_head_series:
            nn.init.zeros_(head.task_embedding.weight)

    def set_class_text_embeddings(self, embeddings):
        for head in self.action_head_series:
            head.set_class_text_embeddings(embeddings)

    def _reset_parameters(self):
        # init all parameters.
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

            # initialize the bias for focal loss.
            if self.use_focal:
                if p.shape[-1] == self.num_classes:
                    nn.init.constant_(p, self.bias_value)

    @staticmethod
    def _init_box_pooler(cfg, input_shape):

        in_features = cfg.MODEL.ROI_HEADS.IN_FEATURES
        pooler_resolution = cfg.MODEL.ROI_BOX_HEAD.POOLER_RESOLUTION
        pooler_scales = tuple(1.0 / input_shape[k].stride for k in in_features)
        sampling_ratio = cfg.MODEL.ROI_BOX_HEAD.POOLER_SAMPLING_RATIO
        pooler_type = cfg.MODEL.ROI_BOX_HEAD.POOLER_TYPE

        # If StandardROIHeads is applied on multiple feature maps (as in FPN),
        # then we share the same predictors and therefore the channel counts must be the same
        in_channels = [input_shape[f].channels for f in in_features]
        # Check all channel counts are equal
        assert len(set(in_channels)) == 1, in_channels

        box_pooler = ROIPooler(
            output_size=pooler_resolution,
            scales=pooler_scales,
            sampling_ratio=sampling_ratio,
            pooler_type=pooler_type,
        )
        return box_pooler

        
    #             class_logits, pred_bboxes, proposal_features = rcnn_head(features, bboxes, proposal_features, self.box_pooler)

    #                 inter_class_logits.append(class_logits)
    #                 inter_pred_bboxes.append(pred_bboxes)
          

    def forward_joint(self, use_detect, multimodal_features, features,
                      det_bboxes, det_features, action_features,
                      action_priors=None,
                      lang=None, lang_mask=None,
                      object_cond_topk=60,
                      object_cond_mask=True):
        """Run one shared decoder pass over detection and action queries.

        A task mask lets every action query attend to perception queries and
        applies a causal mask over the action history block. When
        ``object_cond_mask`` is enabled, each layer scores detection queries by
        confidence and instruction relevance, then masks unselected detection
        queries from action attention in the next layer.
        """
        bs = len(features[0])

        groups = []
        n_det = 0
        if use_detect:
            n_det = det_features.shape[0]
            groups.append(('det', n_det))
        n_act = action_features.shape[1]
        groups.append(('act', n_act))

        task_ids = []
        for name, size in groups:
            task_id = 0 if name == 'det' else 2
            task_ids.extend([task_id] * size)
        task_ids = torch.tensor(task_ids, dtype=torch.long, device=action_features.device)

        joint_mask = _build_joint_mask(groups, device=action_features.device,
                                       dtype=action_features.dtype)
        parts = []
        if use_detect:
            parts.append(det_features[None].repeat(bs, 1, 1))
        parts.append(action_features)
        queries = torch.cat(parts, dim=1)

        bboxes = det_bboxes
        if action_priors is None:
            action_priors = torch.zeros(bs, n_act, 4, device=action_features.device,
                                        dtype=action_features.dtype)
        actions = action_priors

        inter_class_logits = []
        inter_pred_bboxes = []
        inter_pred_actions = []

        for head_idx, rcnn_action_head in enumerate(self.action_head_series):
            class_logits, pred_bboxes, pred_actions, multimodal_features, queries = \
                rcnn_action_head.forward_joint(
                    multimodal_features, queries, task_ids, joint_mask,
                    bboxes, actions, use_detect, n_det)

            if use_detect:
                inter_class_logits.append(class_logits)
                inter_pred_bboxes.append(pred_bboxes)
                bboxes = pred_bboxes.detach()
            # Only the current action query is supervised; history queries are
            # context for the decoder.
            inter_pred_actions.append(pred_actions[:, -1:])
            actions = pred_actions.detach()

            if use_detect and object_cond_mask and head_idx < len(self.action_head_series) - 1:
                k = min(object_cond_topk, n_det)
                if k < n_det:
                    if self.use_focal:
                        conf = class_logits.sigmoid().max(dim=-1).values
                    else:
                        conf = class_logits.softmax(dim=-1)[:, :, :-1].max(dim=-1).values
                    lang_rel = rcnn_action_head._language_relevance(
                        class_logits, lang, lang_mask, self.use_focal)

                    score = conf * lang_rel
                    labels = _pred_class_labels(class_logits, self.use_focal)
                    selected = _nms_topk_indices(score, pred_bboxes, labels, k)

                    keep = torch.zeros(bs, n_det, device=score.device, dtype=torch.bool)
                    keep.scatter_(1, selected, True)
                    bias = torch.where(keep.unsqueeze(1), 0.0, -1e4)

                    q_len = queries.shape[1]
                    action_bias = torch.zeros(
                        bs, 1, q_len, q_len, device=score.device, dtype=class_logits.dtype)
                    action_bias[:, :, n_det:, :n_det] = bias.unsqueeze(2)
                    joint_mask = joint_mask + action_bias

        if self.return_intermediate:
            return (
                torch.stack(inter_class_logits) if use_detect else None,
                torch.stack(inter_pred_bboxes) if use_detect else None,
                torch.stack(inter_pred_actions),
            )

        return (
            inter_class_logits[-1][None] if use_detect else None,
            inter_pred_bboxes[-1][None] if use_detect else None,
            inter_pred_actions[-1][None],
        )


class RCNNActionHead(nn.Module):

    def __init__(self, cfg, d_model, num_classes, dim_feedforward=2048, nhead=8, dropout=0.1, activation="relu",
                 scale_clamp: float = _DEFAULT_SCALE_CLAMP, bbox_weights=(2.0, 2.0, 1.0, 1.0)):
        super().__init__()

        self.d_model = d_model

        # Task tokens distinguish det (0), seg (1) and action (2) queries when
        # they share one decoder pass.
        self.task_embedding = nn.Embedding(3, d_model)

        self.multimodal_self_attn = TransformerEncoderLayer(
            d_model,
            nhead,
            dim_feedforward,
            dropout,
        )
        self.inst_interact = TransformerDecoderLayer(
            d_model,
            nhead,
            dim_feedforward,
            dropout,
        )

        self.activation = _get_activation_fn(activation)

        # action mlp
        num_reg = cfg.MODEL.SparseRCNN.NUM_REG
        reg_module = list()
        for _ in range(num_reg):
            reg_module.append(nn.Linear(d_model, d_model, False))
            reg_module.append(nn.LayerNorm(d_model))
            reg_module.append(nn.ReLU(inplace=True))
        self.reg_module = nn.ModuleList(reg_module)
        
        # action pred.
        self.actions_delta = nn.Linear(d_model, 4)
        
        ######################
        # detect mlp
        num_cls = cfg.MODEL.SparseRCNN.NUM_CLS
        cls_module = list()
        for _ in range(num_cls):
            cls_module.append(nn.Linear(d_model, d_model, False))
            cls_module.append(nn.LayerNorm(d_model))
            cls_module.append(nn.ReLU(inplace=True))
        self.detect_cls_module = nn.ModuleList(cls_module)

        # detect cls.
        num_reg = cfg.MODEL.SparseRCNN.NUM_REG
        reg_module = list()
        for _ in range(num_reg):
            reg_module.append(nn.Linear(d_model, d_model, False))
            reg_module.append(nn.LayerNorm(d_model))
            reg_module.append(nn.ReLU(inplace=True))
        self.detect_reg_module = nn.ModuleList(reg_module)
        
        # detect bbox.
        self.use_focal = cfg.MODEL.SparseRCNN.USE_FOCAL
        if self.use_focal:
            self.class_logits = nn.Linear(d_model, num_classes)
        else:
            self.class_logits = nn.Linear(d_model, num_classes + 1)
        self.bboxes_delta = nn.Linear(d_model, 4)
        self.scale_clamp = scale_clamp
        self.bbox_weights = bbox_weights

        # Filled by Agent with the same BERT encoder used for instructions.
        # Shape is [num_classes, hidden_dim], L2-normalized along hidden_dim.
        self.register_buffer('class_text_embeddings', torch.zeros(0, d_model), persistent=True)

    def set_class_text_embeddings(self, embeddings):
        embeddings = embeddings.detach().to(self.class_text_embeddings)
        if self.class_text_embeddings.shape == embeddings.shape:
            self.class_text_embeddings.copy_(embeddings)
        else:
            self.register_buffer('class_text_embeddings', embeddings, persistent=True)

    
    def apply_deltas(self, deltas, boxes):
        """
        Apply transformation `deltas` (dx, dy, dw, dh) to `boxes`.

        Args:
            deltas (Tensor): transformation deltas of shape (N, k*4), where k >= 1.
                deltas[i] represents k potentially different class-specific
                box transformations for the single box boxes[i].
            boxes (Tensor): boxes to transform, of shape (N, 4)
        """
        boxes = boxes.to(deltas.dtype)

        widths = boxes[:, 2] - boxes[:, 0]
        heights = boxes[:, 3] - boxes[:, 1]
        ctr_x = boxes[:, 0] + 0.5 * widths
        ctr_y = boxes[:, 1] + 0.5 * heights

        wx, wy, ww, wh = self.bbox_weights
        dx = deltas[:, 0::4] / wx
        dy = deltas[:, 1::4] / wy
        dw = deltas[:, 2::4] / ww
        dh = deltas[:, 3::4] / wh

        # Prevent sending too large values into torch.exp()
        dw = torch.clamp(dw, max=self.scale_clamp)
        dh = torch.clamp(dh, max=self.scale_clamp)

        pred_ctr_x = dx * widths[:, None] + ctr_x[:, None]
        pred_ctr_y = dy * heights[:, None] + ctr_y[:, None]
        pred_w = torch.exp(dw) * widths[:, None]
        pred_h = torch.exp(dh) * heights[:, None]

        pred_boxes = torch.zeros_like(deltas)
        pred_boxes[:, 0::4] = pred_ctr_x - 0.5 * pred_w  # x1
        pred_boxes[:, 1::4] = pred_ctr_y - 0.5 * pred_h  # y1
        pred_boxes[:, 2::4] = pred_ctr_x + 0.5 * pred_w  # x2
        pred_boxes[:, 3::4] = pred_ctr_y + 0.5 * pred_h  # y2

        return pred_boxes
    

    def _language_relevance(self, class_logits, lang, lang_mask=None, use_focal=True):
        """Per-query relevance in [0, 1] from instruction-language similarity.

        Class names are embedded with the same BERT encoder as the instruction,
        and the per-token instruction similarity is max-pooled over tokens
        (skipping the [CLS] sentence summary) before being compared with each
        class embedding in that same text space. The per-query score is the
        predicted class distribution weighted by each class's relevance to the
        instruction.
        """
        class_emb = self.class_text_embeddings
        if lang is None or class_emb.numel() == 0:
            raise RuntimeError(
                'lang_topk / lang_conf_topk need `lang` and class text '
                'embeddings, which Agent registers on DynamicHead at init.'
            )

        class_emb = F.normalize(class_emb.to(lang.dtype), dim=-1)
        token_sim = F.normalize(lang, dim=-1) @ class_emb.t()  # [B, T, C]
        if lang_mask is not None:
            valid = lang_mask.to(torch.bool)
        else:
            valid = torch.ones(lang.shape[:2], dtype=torch.bool, device=lang.device)
        if lang.shape[1] > 1:
            valid[:, 0] = False
        token_sim = token_sim.masked_fill(~valid.unsqueeze(-1), -1.0)
        class_rel = token_sim.max(dim=1).values  # [B, C]
        class_rel = 0.5 * (class_rel + 1.0)  # cosine [-1, 1] -> [0, 1]

        if use_focal:
            cls_prob = class_logits.sigmoid()
        else:
            cls_prob = class_logits.softmax(dim=-1)
        # Last class in `object_list` is background; keep it out of both the
        # predicted-class weighting and the normalization denominator.
        n_valid = min(max(1, class_emb.shape[0] - 1), cls_prob.shape[-1])
        cls_prob = cls_prob[..., :n_valid]
        class_rel = class_rel[:, :n_valid]

        denom = cls_prob.sum(dim=-1, keepdim=True).clamp(min=1e-6)
        return (cls_prob * class_rel.unsqueeze(1)).sum(dim=-1) / denom.squeeze(-1)

    def forward_joint(self, multimodal_features, queries, task_ids, joint_mask,
                      det_bboxes, action_priors, use_detect, n_det):
        """Joint decoder step with shared query attention over det and action queries."""
        N, q_len = queries.shape[:2]
        queries = queries + self.task_embedding(task_ids).unsqueeze(0).to(queries.dtype)
        multimodal_features = self.multimodal_self_attn(multimodal_features)

        tgt_padding = torch.zeros(N, q_len, device=queries.device, dtype=queries.dtype)
        mem_len = multimodal_features.shape[1]
        mem_padding = torch.zeros(N, mem_len, device=queries.device, dtype=queries.dtype)
        mem_mask = torch.zeros(1, 1, q_len, mem_len, device=queries.device, dtype=queries.dtype)
        queries = self.inst_interact(
            queries, multimodal_features,
            tgt_mask=joint_mask,
            tgt_key_padding_mask=tgt_padding,
            memory_mask=mem_mask,
            memory_key_padding_mask=mem_padding,
        )

        det_q = queries[:, :n_det] if use_detect else None
        act_q = queries[:, n_det:]

        class_logits = pred_bboxes = None
        if use_detect:
            cls_feature = det_q.clone()
            reg_feature = det_q.clone()
            for cls_layer in self.detect_cls_module:
                cls_feature = cls_layer(cls_feature)
            for reg_layer in self.detect_reg_module:
                reg_feature = reg_layer(reg_feature)
            class_logits = self.class_logits(cls_feature)
            bboxes_deltas = self.bboxes_delta(reg_feature)
            pred_bboxes = self.apply_deltas(bboxes_deltas.view(-1, 4), det_bboxes.view(-1, 4)).view(N, n_det, -1)

        reg_feature = act_q
        for reg_layer in self.reg_module:
            reg_feature = reg_layer(reg_feature)
        pred_delta = self.actions_delta(reg_feature)
        pred_actions = pred_delta + action_priors

        return class_logits, pred_bboxes, pred_actions, multimodal_features, queries
    

def _get_clones(module, N):
    return nn.ModuleList([copy.deepcopy(module) for i in range(N)])


def _get_activation_fn(activation):
    """Return an activation function given a string"""
    if activation == "relu":
        return F.relu
    if activation == "gelu":
        return F.gelu
    if activation == "glu":
        return F.glu
    raise RuntimeError(F"activation should be relu/gelu, not {activation}.")

    
