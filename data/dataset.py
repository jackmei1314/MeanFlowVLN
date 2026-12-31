from collections import defaultdict
from functools import lru_cache
import json
import os
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset
from shapely.geometry import Point, Polygon
from detectron2.structures import Instances, Boxes
from utils.plot_bbox import object_list

@lru_cache(maxsize=64)
def _load_map_image(img_path):
    """Cache full-resolution map images in memory to avoid repeated disk reads."""
    return cv2.imread(img_path, 1)


@lru_cache(maxsize=256)
def _load_obj_labels(label_path, max_w, max_h, area_threshold):
    """Cache parsed object detection annotations per map."""
    if not os.path.exists(label_path):
        return ()
    filtered_content = []
    with open(label_path) as f:
        for str_info in f:
            each_info = list(map(float, str_info.strip('\n').split(' ')))
            goal_cls = each_info[0]
            x_c = each_info[1] * max_w
            y_c = each_info[2] * max_h
            width = each_info[3] * max_w
            height = each_info[4] * max_h
            if width * height > area_threshold:
                filtered_content.append((goal_cls, x_c, y_c, width, height))
    return tuple(filtered_content)


class ObjInfoDataSet(Dataset):
    def __init__(self, dataset_dir):
        self.dataset_dir = dataset_dir

        self.object_name_list = object_list

        self.data = json.load(open(dataset_dir))[0]
        print('obj info len:',len(self.data))

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx]
    

class SimulatorMapDataSet(object):
    def __init__(self, input_batch, dataset_type, num_queries, is_load=False, use_detect=True, train_obj_dataset=None, dataset_dir=None):
        self.num_queries = num_queries
        self.batch = input_batch
        self.dataset_dir = dataset_dir

        self.is_load = is_load
        self.use_detect = use_detect
        self.train_obj_dataset = train_obj_dataset

        self.object_name_list = object_list

        # for storing the complete remote-sensing images and object labels;
        self.map_batch = {}
        self.obj_batch = {}

        self.view_size = (224, 224)
        self.filter_obj_size_thresheld = 48 * 48

        # load images and object labels (cached across batches)
        self._load_images_maps()


    def _load_images_maps(self):
        used_map_names = set()
        need_raw_obj = self.use_detect and self.is_load and (
            self.train_obj_dataset is None or self.is_load == 'student'
        )
        for item in self.batch:
            map_name = item['map_name']

            if map_name not in used_map_names:
                used_map_names.add(map_name)
                if map_name not in self.map_batch:
                    img_path = os.path.join(self.dataset_dir, map_name + '.tif')
                    im = _load_map_image(img_path)
                    self.map_batch[map_name] = im

                    if need_raw_obj:
                        max_h, max_w = im.shape[0], im.shape[1]
                        label_path = os.path.join(self.dataset_dir.replace('train_images', 'labels'), map_name + '.txt')
                        self.obj_batch[map_name] = _load_obj_labels(
                            label_path, max_w, max_h, self.filter_obj_size_thresheld
                        )

        return used_map_names
    
    def get_obj_boundary(self, x_c, y_c, width, height):
        scale = 1
        x_start2 = int(x_c - width/2 * scale)
        y_start2 = int(y_c - height/2 * scale)
        x_end2 = int(x_c + width/2 * scale)
        y_end2 = int(y_c + height/2 * scale)
        
        start_point_array = np.array([
            [x_start2, y_start2],
            [x_end2, y_start2],
            [x_end2, y_end2],
            [x_start2, y_end2],
        ])
        return start_point_array

    def _get_obs(self, corners=None, directions=None, t=None, not_in_train=False, img_aug=False, feedback='student'):
        obs = []
        for i in range(len(self.batch)):
            item = self.batch[i]
            if t is None:
                t_input = 0
            else:
                if t < len(item['gt_path_corners']):
                    t_input = t
                else:
                    t_input = len(item['gt_path_corners']) - 1
            if corners is None:
                view_area_corners = item['gt_path_corners'][t_input]
            else:
                view_area_corners = corners[i]

            # -------------------------------------------------------------------------------------- #
            # 1. generate view area
            # -------------------------------------------------------------------------------------- #
            width = self.view_size[0]
            height = self.view_size[1]
            dst_pts = np.array([[0, 0],
                                [width - 1, 0],
                                [width - 1, height - 1],
                                [0, height - 1]], dtype="float32")

            view_area_corners = np.array(view_area_corners)
            img_coord_view_area_corners = view_area_corners
            for xx in range(view_area_corners.shape[0]):
                img_coord_view_area_corners[xx] = self.gps_to_img_coords(view_area_corners[xx], item)
            img_coord_view_area_corners = np.array(img_coord_view_area_corners, dtype="float32")

            # Perspective transform matrix
            M = cv2.getPerspectiveTransform(img_coord_view_area_corners, dst_pts)
            
            # Warp map image to current view
            im_view = cv2.warpPerspective(self.map_batch[item['map_name']], M, (width, height))

            # -------------------------------------------------------------------------------------- #
            # Object info
            # -------------------------------------------------------------------------------------- #
            view_obj_bbox = []
            view_obj_cls = []

            if not not_in_train and self.use_detect:
                if self.train_obj_dataset is None or feedback == 'student':
                    current_aera = Polygon(img_coord_view_area_corners)
                    view_min_x = float(img_coord_view_area_corners[:, 0].min())
                    view_max_x = float(img_coord_view_area_corners[:, 0].max())
                    view_min_y = float(img_coord_view_area_corners[:, 1].min())
                    view_max_y = float(img_coord_view_area_corners[:, 1].max())
                    for each_info in self.obj_batch.get(item['map_name'], ()):
                        (goal_cls, x_c, y_c, obj_w, obj_h) = each_info
                        # Fast AABB rejection before constructing Shapely Polygon
                        half_w = obj_w * 0.5
                        half_h = obj_h * 0.5
                        if (x_c - half_w < view_min_x or x_c + half_w > view_max_x or
                                y_c - half_h < view_min_y or y_c + half_h > view_max_y):
                            continue
                        obj_range = self.get_obj_boundary(x_c, y_c, obj_w, obj_h)
                        if current_aera.contains(Polygon(obj_range)):
                            aff_des_corners = cv2.perspectiveTransform(obj_range.reshape([-1, 1, 2]).astype(np.float32), M)
                            aff_des_corners = aff_des_corners.reshape([4, 2]).astype(np.int16)
                            x_min, x_max, y_min, y_max = (
                                np.min(aff_des_corners[:, 0]), np.max(aff_des_corners[:, 0]),
                                np.min(aff_des_corners[:, 1]), np.max(aff_des_corners[:, 1]),
                            )
                            view_obj_bbox.append([x_min, y_min, x_max, y_max])
                            view_obj_cls.append(int(goal_cls))
                else:
                    name = '{}_{}_{}'.format(item['map_name'], item['route_index'], str(t))
                    obj_info = self.train_obj_dataset[name]
                    view_obj_bbox = obj_info['view_obj_bbox']
                    view_obj_cls = obj_info['view_obj_cls']

            if len(view_obj_cls) == 0:
                view_obj_bbox.append([0, 0, 1e-6, 1e-6])
                view_obj_cls.append(60)

            boxes = torch.tensor(view_obj_bbox)
            labels = torch.tensor(view_obj_cls)
            
            max_bbox_number = self.num_queries
            if len(boxes) > max_bbox_number:
                boxes = boxes[:max_bbox_number]
                labels = labels[:max_bbox_number]

            # Create Detectron2 Instances object
            image_size = self.view_size
            instances = Instances(image_size)
            instances.gt_boxes = Boxes(boxes)
            instances.gt_classes = labels

            obs.append({
                'map_name': item['map_name'],
                'map_size': self.map_batch[item['map_name']].shape,
                'route_index': item['route_index'],

                'gps_botm_left': item['gps_botm_left'],
                'gps_top_right': item['gps_top_right'],

                'lng_ratio': item['lng_ratio'],
                'lat_ratio': item['lat_ratio'],
                'starting_angle': item['angle'],

                'current_view': im_view,
                # 'current_seg_view': seg_view,

                'gt_path_corners': item['gt_path_corners'],
                'view_area_corners': view_area_corners,

                'instructions': item['instructions'],

                'view_obj_bbox': np.array(view_obj_bbox),
                'view_obj_cls': np.array(view_obj_cls),
                'instances': instances,

                'img_w': self.view_size[0],
                'img_h': self.view_size[1],
                'des_object_name': item['des_object_name'],
            })

        return obs

    @staticmethod
    def gps_to_img_coords(gps, ob):
        gps_botm_left, gps_top_right = ob['gps_botm_left'], ob['gps_top_right']
        lng_ratio, lat_ratio = ob['lng_ratio'], ob['lat_ratio']

        return int(round((gps[1] - gps_botm_left[1]) / lat_ratio)), int(round((gps_top_right[0] - gps[0]) / lat_ratio))

#################


class SimulatorBatchMap(Dataset):
    def __init__(self, anno_dir, dataset_dir, splits, seed=0, iou=0.5):
        self.iou_thresheld = iou
        self.dataset_dir = dataset_dir
        self.data_list = []

        for split in splits:
            data = json.load(open(os.path.join(anno_dir, '%s_data.json' % split))) # [:50]
            for item in data:
                item['angle'] = round(item['angle']) % 360
                for i in range(len(item['gt_path_corners'])):
                    item['gt_path_corners'][i] = np.array(item['gt_path_corners'][i])


                self.data_list.append(item)

            print('%s loaded with %d instructions, using splits: %s' % (self.__class__.__name__, len(data), split))


    def __len__(self):
        return len(self.data_list)

    def __getitem__(self, idx):
        return self.data_list[idx]

    # Nav Evaluation
    @staticmethod
    def _eval_item(gt_path, gt_corners, path, corners, progress, iou_thresheld):
        scores = {}
        scores['trajectory_lengths'] = np.sum([np.linalg.norm(a - b) for a, b in zip(path[:-1], path[1:])])
        scores['trajectory_lengths'] = scores['trajectory_lengths'] * 11.13 * 1e4
        gt_whole_lengths = np.sum([np.linalg.norm(a - b) for a, b in zip(gt_path[:-1], gt_path[1:])]) * 11.13 * 1e4
        gt_net_lengths = np.linalg.norm(gt_path[0] - gt_path[-1]) * 11.13 * 1e4

        scores['iou'] = progress[-1]  # same as compute_iou(corners[-1], gt_corners[-1])

        scores['gp'] = gt_net_lengths - np.linalg.norm(path[-1] - gt_path[-1]) * 11.13 * 1e4
        scores['oracle_gp'] = gt_net_lengths - np.min([np.linalg.norm(path[x] - gt_path[-1]) for x in range(len(path))]) * 11.13 * 1e4
        
        scores['success'] = float(progress[-1] >= iou_thresheld)
        # if the end point center not be included, it will be set for not arrived.
        _center = np.mean(gt_corners[-1], axis=0)
        _point = Point(_center)
        _poly = Polygon(np.array(corners[-1]))
        if not _poly.contains(_point):
            scores['success'] = float(0)

        _center = np.mean(corners[-1], axis=0)
        _point = Point(_center)
        _poly = Polygon(np.array(gt_corners[-1]))
        if not _poly.contains(_point):
            scores['success'] = float(0)

        scores['oracle_success'] = float(any(np.array(progress) >= iou_thresheld))
        scores['gt_length'] = gt_whole_lengths
        scores['spl'] = scores['success'] * gt_net_lengths / max(scores['trajectory_lengths'], gt_net_lengths, 0.01)

        return scores

    def eval_metrics(self, preds, human_att_eval=False):
        """ Evaluate each agent trajectory based on how close it got to the goal location
        the path contains [view_id, angle, vofv]"""

        metrics = defaultdict(list)
        if human_att_eval:
            for k in preds.keys():
                if 'human_att_performance' in preds[k].keys():
                    metrics['human_att_performance'] += preds[k]['human_att_performance']
                    nss = np.mean(preds[k]['nss'])
                    if nss == nss:
                        metrics['nss'].append(nss)
            metrics['human_att_performance'] = np.mean(metrics['human_att_performance'], axis=0)
            metrics['nss'] = np.mean(metrics['nss'])
            if metrics['nss'] == metrics['nss']:
                avg_metrics = {"HA_precision": metrics['human_att_performance'][0],
                               "HA_recall": metrics['human_att_performance'][0],
                               "nss": metrics['nss']}
            else:
                avg_metrics = {"HA_precision": 0, "HA_recall": 0, "nss": 0}
            return avg_metrics, metrics

        for k in preds.keys():
            item = preds[k]
            
            instr_id = item['instr_id']
            dia_number = 0
            if 'num_dia' in preds[k].keys():
                dia_number = preds[k]['num_dia']
            traj = [np.mean(x[0], axis=0) for x in item['path_corners']]  # x = (corners, directions)
            corners = [np.array(x[0]) for x in item['path_corners']]  # x = (corners, directions)
            progress = [x for x in item['gt_progress']]
            gt_corners = [np.array(x) for x in item['gt_path_corners']]
            gt_trajs = [np.mean(x, axis=0) for x in item['gt_path_corners']]

            traj_scores = self._eval_item(gt_trajs, gt_corners, traj, corners, progress, self.iou_thresheld)
   
            for k, v in traj_scores.items():
                if k == 'iou' and traj_scores['success']:
                    metrics[k].append(v)
                else:
                    metrics[k].append(v)

            if dia_number == 1:
                metrics['success_1'].append(traj_scores['success'])
                metrics['spl_1'].append(traj_scores['spl'])
                metrics['gp_1'].append(traj_scores['gp'])
            elif dia_number == 2:
                metrics['success_2'].append(traj_scores['success'])
                metrics['spl_2'].append(traj_scores['spl'])
                metrics['gp_2'].append(traj_scores['gp'])
            else:
                metrics['success_else'].append(traj_scores['success'])
                metrics['spl_else'].append(traj_scores['spl'])
                metrics['gp_else'].append(traj_scores['gp'])

            if traj_scores['trajectory_lengths'] > 150:
                metrics['success_long'].append(traj_scores['success'])
                metrics['spl_long'].append(traj_scores['spl'])
                metrics['gp_long'].append(traj_scores['gp'])
            else:
                metrics['success_short'].append(traj_scores['success'])
                metrics['spl_short'].append(traj_scores['spl'])
                metrics['gp_short'].append(traj_scores['gp'])
            metrics['instr_id'].append(instr_id)

        avg_metrics = {
            # 'steps': np.mean(metrics['trajectory_steps']),
            'lengths': np.mean(metrics['trajectory_lengths']),
            'sr': np.mean(metrics['success']) * 100,
            'oracle_sr': np.mean(metrics['oracle_success']) * 100,
            'spl': np.mean(metrics['spl']) * 100,
            'gp': np.mean(metrics['gp']),
            'oracle_gp': np.mean(metrics['oracle_gp']),
            'gt_length': np.mean(metrics['gt_length']),
            'iou': np.mean(metrics['iou']),
        }
        if len(metrics['success_1']) != 0:
            avg_metrics['num_1'] = len(metrics['success_1'])
            avg_metrics['spl_1'] = np.mean(metrics['spl_1']) * 100
            avg_metrics['sr_1'] = np.mean(metrics['success_1']) * 100
            avg_metrics['gp_1'] = np.mean(metrics['gp_1'])

        if len(metrics['success_2']) != 0:
            avg_metrics['num_2'] = len(metrics['success_2'])
            avg_metrics['spl_2'] = np.mean(metrics['spl_2']) * 100
            avg_metrics['sr_2'] = np.mean(metrics['success_2']) * 100
            avg_metrics['gp_2'] = np.mean(metrics['gp_2'])

        if len(metrics['success_else']) != 0:
            avg_metrics['num_else'] = len(metrics['success_else'])
            avg_metrics['spl_else'] = np.mean(metrics['spl_else']) * 100
            avg_metrics['sr_else'] = np.mean(metrics['success_else']) * 100
            avg_metrics['gp_else'] = np.mean(metrics['gp_else'])

        return avg_metrics, metrics


def simple_cat_collate(data):
    if isinstance(data, list):
        return data
    elif isinstance(data, dict):
        return [data]


