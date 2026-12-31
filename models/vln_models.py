import math
from collections import OrderedDict
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from torchvision.transforms import v2
from transformers import AutoModel
from detectron2.config import get_cfg, CfgNode as CN

from models.transformer import Qwen2RMSNorm
from models.detector import SparseRCNN

def add_diffusiondet_config(cfg):
    """
    Add config for SparseRCNN
    """
    cfg.MODEL.ROI_BOX_HEAD.POOLER_RESOLUTION = 4


    cfg.MODEL.SparseRCNN = CN()
    cfg.MODEL.SparseRCNN.NUM_CLASSES = 61
    cfg.MODEL.SparseRCNN.NUM_PROPOSALS = 120

    # RCNN Head.
    cfg.MODEL.SparseRCNN.NHEADS = 16
    cfg.MODEL.SparseRCNN.DROPOUT = 0.1
    cfg.MODEL.SparseRCNN.DIM_FEEDFORWARD = 768
    cfg.MODEL.SparseRCNN.ACTIVATION = 'relu'
    cfg.MODEL.SparseRCNN.HIDDEN_DIM = 768
    cfg.MODEL.SparseRCNN.NUM_CLS = 1
    cfg.MODEL.SparseRCNN.NUM_REG = 3
    cfg.MODEL.SparseRCNN.NUM_HEADS = 2

    # Dynamic Conv.
    cfg.MODEL.SparseRCNN.NUM_DYNAMIC = 2
    cfg.MODEL.SparseRCNN.DIM_DYNAMIC = 64

    # Loss.
    cfg.MODEL.SparseRCNN.CLASS_WEIGHT = 2.0
    cfg.MODEL.SparseRCNN.GIOU_WEIGHT = 2.0
    cfg.MODEL.SparseRCNN.L1_WEIGHT = 5.0
    cfg.MODEL.SparseRCNN.DEEP_SUPERVISION = True
    cfg.MODEL.SparseRCNN.NO_OBJECT_WEIGHT = 0.1

    # Focal Loss.
    cfg.MODEL.SparseRCNN.USE_FOCAL = True
    cfg.MODEL.SparseRCNN.USE_FED_LOSS = False
    cfg.MODEL.SparseRCNN.ALPHA = 0.25
    cfg.MODEL.SparseRCNN.GAMMA = 2.0
    cfg.MODEL.SparseRCNN.PRIOR_PROB = 0.01

    # Dynamic K
    cfg.MODEL.SparseRCNN.OTA_K = 5

    # Diffusion
    cfg.MODEL.SparseRCNN.SNR_SCALE = 2.0
    cfg.MODEL.SparseRCNN.SAMPLE_STEP = 1

    # Inference
    cfg.MODEL.SparseRCNN.USE_NMS = True

    # Swin Backbones
    cfg.MODEL.SWIN = CN()
    cfg.MODEL.SWIN.SIZE = 'B'  # 'T', 'S', 'B'
    cfg.MODEL.SWIN.USE_CHECKPOINT = False
    cfg.MODEL.SWIN.OUT_FEATURES = (0, 1, 2, 3)  # modify

    # Optimizer.
    cfg.SOLVER.OPTIMIZER = "ADAMW"
    cfg.SOLVER.BACKBONE_MULTIPLIER = 1.0

    # TTA.
    cfg.TEST.AUG.MIN_SIZES = (400, 500, 600, 640, 700, 900, 1000, 1100, 1200, 1300, 1400, 1800, 800)
    cfg.TEST.AUG.CVPODS_TTA = True
    cfg.TEST.AUG.SCALE_FILTER = True
    cfg.TEST.AUG.SCALE_RANGES = ([96, 10000], [96, 10000], 
                                 [64, 10000], [64, 10000],
                                 [64, 10000], [0, 10000],
                                 [0, 10000], [0, 256],
                                 [0, 256], [0, 192],
                                 [0, 192], [0, 96],
                                 [0, 10000])

def setup_cfg(args):
    # load config from file and command-line arguments
    cfg = get_cfg()
    # To use demo for Panoptic-DeepLab, please uncomment the following two lines.
    # add_panoptic_deeplab_config(cfg)
    add_diffusiondet_config(cfg)
    cfg.MODEL.SparseRCNN.NUM_HEADS = max(1, int(getattr(args, 'detect_decoder_layers', 2)))
    # add_model_ema_configs(cfg)
    # Set score_threshold for builtin models

    threshold = 0.5
    cfg.MODEL.RETINANET.SCORE_THRESH_TEST = threshold
    cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = threshold
    cfg.MODEL.PANOPTIC_FPN.COMBINE.INSTANCES_CONFIDENCE_THRESH = threshold

    cfg.object_list = ['Fixed-wing Aircraft', 'Private Aircraft', 'Cargo Plane', 'Helicopter', 
                       'Passenger Vehicle', 'Private Car', 'Bus', 'Pickup Truck', 'Utility Truck',
                         'Truck', 'Cargo Truck', 'Truck w/Box', 'Truck Tractor', 'Trailer', 'Truck w/Flatbed', 
                         'Truck w/Liquid', 'Crane Truck', 'Railway Vehicle', 'Passenger Car', 'Cargo Car', 'Flat Car', 
                         'Tank car', 'Locomotive', 'Maritime Vessel', 'Motorboat', 'Sailboat', 'Tugboat', 'Barge', 
                         'Fishing Vessel', 'Ferry', 'Yacht', 'Container Ship', 'Oil Tanker', 'Engineering Vehicle', 
                         'Tower crane', 'Container Crane', 'Reach Stacker', 'Straddle Carrier', 'Mobile Crane', 'Dump Truck', 
                         'Haul Truck', 'Scraper/Tractor', 'Front loader/Bulldozer', 'Excavator', 'Cement Mixer', 'Ground Grader', 
                         'Hut/Tent', 'Shed', 'Building', 'Aircraft Hangar', 'Damaged Building', 'Facility', 'Construction Site', 'Vehicle Lot', 
                         'Helipad', 'Storage Tank', 'Shipping container lot', 'Shipping Container', 'Pylon', 'Tower','background']
    cfg.freeze()
    return cfg


class LanguageModel(nn.Module):
    def __init__(self,args):
        super(LanguageModel, self).__init__()
        self.llm = AutoModel.from_pretrained('bert-base-uncased')

    def forward(self, ids, mask):
        llm_output = self.llm(ids,attention_mask=mask)
        sequence_output = llm_output['last_hidden_state']  
        return sequence_output


class ProjectorHead(nn.Module):
    def __init__(self, input_dim=768, hidden_dim=768, output_dim=None):
        super().__init__()
        if output_dim is None:
            output_dim = input_dim
            
        self.layers = nn.Sequential(OrderedDict([
            ('0', nn.Linear(input_dim, hidden_dim)),
            ('1', nn.LayerNorm(hidden_dim)),
            ('2', nn.GELU()),
            ('3', nn.Linear(hidden_dim, output_dim)),
        ]))
    
    def forward(self, x):
        return self.layers(x)

class Projectors(nn.Module):
    def __init__(self, vit_dim=768):
        super().__init__()
        # Separate projection heads for CLS token and patch tokens
        self.heads = nn.ModuleDict({
            'dinov3radio_vitg16': nn.ModuleDict({
                'cls': ProjectorHead(vit_dim, vit_dim, vit_dim),
                'patch': ProjectorHead(vit_dim, vit_dim, vit_dim),
            })
        })
    
    def forward(self, cls_token, patch_tokens):
        cls_proj = self.heads['dinov3radio_vitg16']['cls'](cls_token)
        patch_proj = self.heads['dinov3radio_vitg16']['patch'](patch_tokens)
        return cls_proj, patch_proj


class SinusoidalPositionEmbedding2D(nn.Module):
    """2D sinusoidal position encoding for a square patch grid."""

    def __init__(self, dim):
        super().__init__()
        assert dim % 2 == 0
        self.dim = dim

    def forward(self, grid_h, grid_w, device, dtype):
        half = self.dim // 2
        dim_t = torch.arange(half, device=device, dtype=torch.float32)
        freq = 1.0 / (10000 ** (2 * (dim_t // 2) / half))

        pos_h = torch.arange(grid_h, device=device, dtype=torch.float32)[:, None] * freq[None, :]
        pos_w = torch.arange(grid_w, device=device, dtype=torch.float32)[:, None] * freq[None, :]

        pe_h = torch.cat([pos_h.sin(), pos_h.cos()], dim=-1)
        pe_w = torch.cat([pos_w.sin(), pos_w.cos()], dim=-1)

        pe_h = pe_h.unsqueeze(1).expand(grid_h, grid_w, self.dim).reshape(1, grid_h * grid_w, self.dim)
        pe_w = pe_w.unsqueeze(0).expand(grid_h, grid_w, self.dim).reshape(1, grid_h * grid_w, self.dim)
        return (pe_h + pe_w).to(dtype)


class PatchMerger2D(nn.Module):
    """Merge 2x2 spatial patches with an MLP, like Qwen-VL's PatchMerger."""

    def __init__(self, in_dim, out_dim=None, merge_size=2):
        super().__init__()
        self.merge_size = merge_size
        out_dim = in_dim if out_dim is None else out_dim
        hidden_dim = in_dim * merge_size * merge_size
        self.norm = nn.LayerNorm(in_dim)
        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, x):
        """x: [B, HW, C] -> [B, HW / merge_size^2, C]."""
        B, HW, C = x.shape
        merge = self.merge_size
        grid = int(math.sqrt(HW))
        assert grid * grid == HW, f"patch sequence is not square: {HW}"
        assert grid % merge == 0

        x = self.norm(x)
        x = x.view(B, grid // merge, merge, grid // merge, merge, C)
        x = x.permute(0, 1, 3, 2, 4, 5).reshape(B, (grid // merge) ** 2, merge * merge * C)
        return self.mlp(x)
    
class VisionModel(nn.Module):
    def __init__(self, args):
        super(VisionModel, self).__init__()
        REPO_DIR = args.REPO_DIR
        weights_DIR = args.weights_DIR

        # Load EUPE backbone
        eupe_vitb16 = torch.hub.load(REPO_DIR, 'eupe_vitb16', source='local', weights=weights_DIR)

        img_size = 224
        self.transform = self.make_transform(img_size)

        # Move backbone to target device
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.eupe_vitb16 = eupe_vitb16.to(self.device)
        self.eupe_vitb16.eval()

        for param in self.eupe_vitb16.parameters():
            param.requires_grad = False

        self.Projectors = Projectors(vit_dim=self.eupe_vitb16.embed_dim).to(self.device)
        self.spatial_compression = PatchMerger2D(
            in_dim=self.eupe_vitb16.embed_dim,
            out_dim=args.vision_demb,
            merge_size=2,
        ).to(self.device)
        self.pos_embed_2d = SinusoidalPositionEmbedding2D(args.vision_demb).to(self.device)
        self.norm_cls = Qwen2RMSNorm(args.vision_demb)
        self.norm_patch = Qwen2RMSNorm(args.vision_demb)

    def make_transform(self, resize_size: int = 224):
        """Apply float conversion and ImageNet normalization."""
        to_float = v2.ToDtype(torch.float32, scale=True)
        normalize = v2.Normalize(
            mean=(0.485, 0.456, 0.406),
            std=(0.229, 0.224, 0.225),
        )
        return v2.Compose([to_float, normalize])
    
    def resize_and_normalize(self, image, target_size=224):
        """Resize image tensor to target_size if needed."""
        # image shape: [B, C, H, W] or [C, H, W]
        original_shape = image.shape
        
        if image.shape[-2] != target_size or image.shape[-1] != target_size:
            if len(original_shape) == 3:  # [C, H, W]
                image = image.unsqueeze(0)  # [1, C, H, W]
                image = torch.nn.functional.interpolate(
                    image, size=(target_size, target_size), 
                    mode='bilinear', align_corners=False
                )
                image = image.squeeze(0)  # [C, H, W]
            else:  # [B, C, H, W]
                image = torch.nn.functional.interpolate(
                    image, size=(target_size, target_size), 
                    mode='bilinear', align_corners=False
                )
        
        return image

    def forward(self, image):
        """
        Args:
            image: input tensor in [C, H, W] or [B, C, H, W], value range [0, 255] or [0, 1].
        Returns:
            cls_proj, compressed_features, spatial_features
        """
        with torch.autocast(self.device, dtype=torch.bfloat16):
            # Ensure 4D batch dimension
            if image.dim() == 3:
                # [C, H, W] -> [1, C, H, W]
                image = image.unsqueeze(0)
            
            # Move to target device
            image = image.to(self.device)
            
            # Rescale from [0, 255] to [0, 1] if necessary
            if image.max() > 1.0:
                image = image / 255.0
            
            # Apply normalization transform
            batch_img = self.transform(image)
            
            # Forward through EUPE backbone
            outputs = self.eupe_vitb16.forward_features(batch_img)
            
            # Extract CLS and patch tokens
            if isinstance(outputs, dict):
                clstoken = outputs["x_norm_clstoken"]
                patchtokens = outputs["x_norm_patchtokens"]
            else:
                clstoken, patchtokens = outputs[0], outputs[1]
                
        # Project and normalize
        cls_proj, patch_proj = self.Projectors(clstoken, patchtokens)

        # Reshape to spatial grid [B, 196, 768] -> [B, 14, 14, 768] -> [B, 768, 14, 14]
        batch_size, seq_len, hidden_dim = patch_proj.shape
        grid_size = int(seq_len ** 0.5)  # 14
        spatial_features = patch_proj.view(batch_size, grid_size, grid_size, hidden_dim)
        spatial_features = spatial_features.permute(0, 3, 1, 2)  # [B, 768, 14, 14]

        # 2x2 PatchMerger: [B, 196, 768] -> [B, 49, 768]
        pos_embed = self.pos_embed_2d(grid_size, grid_size, patch_proj.device, patch_proj.dtype)
        compressed_features = self.norm_patch(self.spatial_compression(patch_proj + pos_embed))
        cls_proj = self.norm_cls(cls_proj)
        return cls_proj, compressed_features, spatial_features


class ActionModel(nn.Module):
    def __init__(self,args):
        super().__init__()
        self.args = args
        # direction model
        self.dire_model = direction_model(self.args).to(args.device_id)
        # detection model
        self.cfg = setup_cfg(self.args)
        self.detection_action_model = SparseRCNN(self.args,self.cfg).to(args.device_id)

                
    def forward(self, **inputs):
       
        # action 
        direction, im_feature_g = inputs['directions'][-1], inputs['frames'][-1]
        direction_g = self.dire_model(direction)
        inputs['frames'][-1] = im_feature_g
        inputs['directions'][-1] = direction_g
        batch_inputs=inputs['batch_inputs']

        navigation_loss, detect_results, output = self.detection_action_model.forward_joint(
            directions=list(inputs['directions']),
            frames=list(inputs['frames']),
            pos=list(inputs['pos']),
            lenths=inputs['lenths'],
            lang=inputs['lang'],
            timestep=inputs['timestep'],
            batch_inputs=batch_inputs,
            do_postprocess=True,
            target=inputs['target'],
            gt_progress=inputs['gt_progress'],
            use_detect=inputs['use_detect'],
            object_cond_topk=inputs.get('object_cond_topk'),
        )
        return navigation_loss, detect_results, output, inputs['directions'][-1], inputs['frames'][-1]
###########################
    
    
class direction_model(nn.Module):
    def __init__(self,args):
        super().__init__()
        self.direction_embedding = nn.Linear(2, args.demb)

    def forward(self, direction):
        return self.direction_embedding(direction)
    
 
