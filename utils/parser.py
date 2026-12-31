import argparse
import os


_UTILS_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_DIR = os.path.abspath(os.path.join(_UTILS_DIR, '..'))
_SRC_ROOT = os.path.abspath(os.path.join(_PROJECT_DIR, '..'))
_WORKSPACE_ROOT = os.path.abspath(os.path.join(_SRC_ROOT, '..'))

_DEFAULT_DATASET_DIR = os.path.join(_WORKSPACE_ROOT, 'datasets')
_DEFAULT_EUPE_REPO_DIR = os.path.join(_SRC_ROOT, 'third_party', 'EUPE')
_DEFAULT_EUPE_WEIGHTS_PATH = os.path.join(_SRC_ROOT, 'third_party', 'pretrained_weights', 'EUPE-ViT-B.pt')


def str2bool(v):
    if isinstance(v, bool):
        return v
    v_low = str(v).lower()
    if v_low in ('yes', 'true', 't', 'y', '1'):
        return True
    if v_low in ('no', 'false', 'f', 'n', '0'):
        return False
    raise argparse.ArgumentTypeError(f'Boolean value expected, got: {v}')


def parse_args():
    parser = argparse.ArgumentParser(description="MeanFlowVLN training and evaluation")

    # Paths
    parser.add_argument('--root_dir', type=str, default=_DEFAULT_DATASET_DIR, help='Dataset root directory')
    parser.add_argument('--output_dir', type=str, default='./logs', help='Output directory for logs, checkpoints, and predictions')
    parser.add_argument('--resume_file', type=str, default=None, help='Path to model checkpoint for training resume or evaluation')
    parser.add_argument('--REPO_DIR', type=str, default=_DEFAULT_EUPE_REPO_DIR, help='Local EUPE repository directory')
    parser.add_argument('--weights_DIR', type=str, default=_DEFAULT_EUPE_WEIGHTS_PATH, help='Path to pretrained EUPE-ViT-B weights')

    # Runtime settings
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--device_id', type=int, default=0)
    parser.add_argument('--accumulation_steps', type=int, default=1)
    parser.add_argument('--mix_precision', type=str2bool, default=False)

    # Schedule and mode
    parser.add_argument('--start_epoch', type=int, default=0, help='Starting epoch index')
    parser.add_argument('--end_epoch', type=int, default=60, help='Total training epochs')
    parser.add_argument('--warmup_epochs', type=int, default=10, help='Warmup epochs for cosine LR schedule')
    parser.add_argument('--inference', action='store_true', default=False, help='Run evaluation only')
    parser.add_argument('--eval_splits', type=str, default='val_seen,val_unseen,t_unseen',
                        help='Comma-separated dataset splits for inference evaluation')
    parser.add_argument('--is_show', type=str2bool, default=False, help='Enable trajectory visualization during inference')

    # Dataset and rollout settings
    parser.add_argument('--dataset_type', type=str, default='traj', help='Annotation split directory under annotations/')
    parser.add_argument('--batch_size', type=int, default=4)
    parser.add_argument('--max_action_len', type=int, default=15)
    parser.add_argument('--use_history_len', type=int, default=3)
    parser.add_argument('--iou_thresheld', type=float, default=0.6)
    parser.add_argument('--init_teacher_obj_label', type=str2bool, default=True)
    parser.add_argument('--save_obj_label_file_name', type=str, default='./tmp_teacher_obj_info.json')

    # Joint decoder, object conditioning, and MeanFlow query settings
    parser.add_argument('--use_detect', type=str2bool, default=True)
    parser.add_argument('--use_joint_decoder', action='store_true', default=True)
    parser.add_argument('--action_history_len', type=int, default=3)
    parser.add_argument('--object_cond_topk', type=int, default=60)
    parser.add_argument('--object_cond_mask', type=str2bool, default=True,
                        help='Mask unselected detection queries from action attention in later layers')
    parser.add_argument('--object_cond_anneal', type=str2bool, default=False,
                        help='Anneal object_cond_topk from num_queries to target over training')
    parser.add_argument('--object_cond_anneal_span', type=int, default=20,
                        help='Epochs after warmup over which top-k annealing finishes')
    parser.add_argument('--object_cond_sel_loss_weight', type=float, default=0.05,
                        help='Weight of explicit object-selection supervision')
    parser.add_argument('--object_cond_sel_margin', type=float, default=0.1,
                        help='Margin for object-selection ranking loss')
    parser.add_argument('--use_flow_query', type=str2bool, default=True)

    # Model architecture hyperparameters
    parser.add_argument('--detect_decoder_layers', type=int, default=2)
    parser.add_argument('--num_queries', type=int, default=120)
    parser.add_argument('--num_classes', type=int, default=60)
    parser.add_argument('--vision_demb', type=int, default=768)
    parser.add_argument('--demb', type=int, default=768)
    parser.add_argument('--encoder_heads', type=int, default=16)
    parser.add_argument('--encoder_layers', type=int, default=2)
    parser.add_argument('--dropout_transformer_encoder', type=float, default=0.1)

    # Optimization and supervision weights
    parser.add_argument('--optim', type=str, default='adamW', choices=['adam', 'adamW'])
    parser.add_argument('--lr', type=float, default=1e-5, help='Peak learning rate')
    parser.add_argument('--min_lr', type=float, default=1e-6, help='Minimum cosine learning rate')
    parser.add_argument('--decay', dest='weight_decay', type=float, default=0.0)
    parser.add_argument('--feedback', type=str, default='student', choices=['teacher', 'student'])
    parser.add_argument('--ml_weight', type=float, default=1.0)
    parser.add_argument('--teacher_weight', type=float, default=1.0)
    parser.add_argument('--nss_w', type=float, default=0.1)
    parser.add_argument('--nss_r', type=int, default=0)

    args, _ = parser.parse_known_args()
    args = postprocess_args(args)
    return args


def postprocess_args(args):
    root_dir = args.root_dir
    dataset_type = args.dataset_type

    # Cached object detection label path
    args.save_obj_label_file_name = '{}_{}.json'.format(
        args.save_obj_label_file_name.split('.json')[0], dataset_type
    )

    # Dataset input paths
    args.train_dataset_dir = os.path.join(root_dir, 'train_images')
    args.val_dataset_dir = os.path.join(root_dir, 'train_images')
    args.label_dir = os.path.join(root_dir, 'labels')
    args.train_anno_dir = os.path.join(root_dir, 'annotations', dataset_type)
    args.val_anno_dir = os.path.join(root_dir, 'annotations', dataset_type)

    # Output subdirectories
    args.ckpt_dir = os.path.join(args.output_dir, 'ckpts')
    args.log_dir = os.path.join(args.output_dir, 'logs')
    args.pred_dir = os.path.join(args.output_dir, 'preds')

    os.makedirs(args.output_dir, exist_ok=True)
    os.makedirs(args.ckpt_dir, exist_ok=True)
    os.makedirs(args.log_dir, exist_ok=True)
    os.makedirs(args.pred_dir, exist_ok=True)
    os.makedirs(os.path.join(args.pred_dir, 'pred_images'), exist_ok=True)
    os.makedirs(os.path.join(args.pred_dir, 'pred_obj_detect'), exist_ok=True)
    os.makedirs(os.path.join(args.pred_dir, 'gt_images'), exist_ok=True)

    return args
