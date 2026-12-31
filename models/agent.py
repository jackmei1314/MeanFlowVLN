import os
import sys
import math
from collections import defaultdict
from thop import profile
import cv2
import copy
import scipy
import random
import numpy as np
import shapely
import shapely.geometry
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Polygon as MplPolygon
from models.vln_models import LanguageModel, VisionModel, ActionModel
from transformers import BertTokenizerFast, AutoTokenizer
from collections import deque
from utils.compute_iou import compute_inscribed_circle_iou
from utils.plot_bbox import plot_detr_bbox_plt, plot_gt_bbox_plt, object_list


def get_direction(start, end):
    vec = np.array(end) - np.array(start)
    _angle = np.arctan2(vec[0], vec[1])  # radians in [-pi, pi]
    _angle = np.degrees(_angle)  # degrees in [-180, 180]
    _angle = (360 - _angle + 90) % 360  # normalize to [0, 360)
    return _angle


class NavCMTAgent(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.args = args
        self.Scheduled_Sampling_threshled = 0
        self.env = None
        self.ds = None
        self.env_name = ''

        # prepare dataset
        self.prepare_dataset = False
        self.collect_dataset = {}

        self.student_loss = 0
        self.teacher_loss = 0
        self.results = {}

        # detect task
        self.use_detect = self.args.use_detect
        self.detect_wight = 0.1


        self.img_aug = True

        # -------------------------------------------------------------------------------------- #
        # # Models
        # -------------------------------------------------------------------------------------- #
        # tokenizer
        self.tokenizer = BertTokenizerFast.from_pretrained('bert-base-uncased') #
        # language model
        self.lang_model = LanguageModel(self.args).to(self.args.device_id)
        # vision model
        self.vision_model = VisionModel(self.args).to(args.device_id)
        # action model
        self.action_model = ActionModel(self.args).to(args.device_id)
        self.current_anneal_topk = getattr(args, 'object_cond_topk', 5)

        # Precompute BERT embeddings for the xView class names so the joint
        # decoder can rank object queries by instruction relevance.
        self.update_class_text_embeddings(verbose=True)
        

        # -------------------------------------------------------------------------------------- #
        # loss functions
        # -------------------------------------------------------------------------------------- #
        self.losses = []

        #########

        # Logs
        sys.stdout.flush()
        self.logs = defaultdict(list)

        # -------------------------------------------------------------------------------------- #
        # max grad in model
        # -------------------------------------------------------------------------------------- #
        weights = [param.data for param in self.lang_model.parameters()]
        max_weight = max([torch.max(weight).item() for weight in weights])
        print("max weight in lang_model:", max_weight)

        weights = [param.data for param in self.vision_model.parameters()]
        max_weight = max([torch.max(weight).item() for weight in weights])
        print("max weight in vision_model:", max_weight)

        weights = [param.data for param in self.action_model.parameters()]
        max_weight = max([torch.max(weight).item() for weight in weights])
        print("max weight in action_model:", max_weight)

        # -------------------------------------------------------------------------------------- #
        # calculate mdoel params
        # -------------------------------------------------------------------------------------- #
        lang_inputs = ['hello word!']
        encoding = self.tokenizer(lang_inputs,  padding=True, return_tensors="pt")
        input_ids = encoding['input_ids'].to(args.device_id)
        attention_mask = encoding['attention_mask'].to(args.device_id)
        self.calculate_params(self.lang_model,(input_ids,attention_mask),'lang model')

        inputs = (torch.randn((1, 3,224,224)).to(args.device_id),)
        self.calculate_params(self.vision_model,inputs,'vision model')
        # -------------------------------------------------------------------------------------- #

    def update_class_text_embeddings(self, verbose=False):
        """Refresh class-name text embeddings from the current language model."""
        if not getattr(self.args, 'object_cond_mask', True):
            return

        
        with torch.no_grad():
            was_training = self.lang_model.training
            self.lang_model.eval()
            class_encoding = self.tokenizer(object_list, padding=True, return_tensors='pt').to(self.args.device_id)
            class_features = self.lang_model(class_encoding['input_ids'], class_encoding['attention_mask'])
            class_mask = class_encoding['attention_mask'].unsqueeze(-1).float()
            class_emb = (class_features * class_mask).sum(dim=1) / class_mask.sum(dim=1)
            class_emb = class_emb / class_emb.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            self.lang_model.train(was_training)
        self.action_model.detection_action_model.head.set_class_text_embeddings(class_emb)
        if verbose:
            print('registered class text embeddings:', tuple(class_emb.shape))

    
    def calculate_params(self,model,inputs,model_name=None):
        flops, params = profile(model, inputs)
        print(model_name,', params:{}, flops:{}'.format(params,flops))

    def get_results(self):
        return self.results


    # rotate first and then move forward;
    def move_view_corners(self, corners, angle, distance, altitude, gps_botm_left, gps_top_right, input_current_direction=None):
        """
        Rotate first and then move forward; return unchanged if hitting the map edge.
        :param corners: The current corners of the view.
        :param angle: The angle to rotate.
        :param distance: The distance to move forward.
        :param altitude: The altitude for zoom calculation.
        :param gps_botm_left: Bottom-left GPS coordinates of the map.
        :param gps_top_right: Top-right GPS coordinates of the map.
        :param input_current_direction: Optional input for the current direction.
        :return: The new corners and the updated direction.
        """

        def move_view_corner_forward(cs, change):  # corners => cs
            new_cs = np.zeros((4, 2))
            new_cs[0] = cs[0] + (cs[0] - cs[3]) / np.linalg.norm((cs[3] - cs[0])) * change
            new_cs[1] = cs[1] + (cs[1] - cs[2]) / np.linalg.norm((cs[2] - cs[1])) * change
            new_cs[2] = cs[2] + (cs[1] - cs[2]) / np.linalg.norm((cs[2] - cs[1])) * change
            new_cs[3] = cs[3] + (cs[0] - cs[3]) / np.linalg.norm((cs[3] - cs[0])) * change
            return new_cs

        def rotation_anticlock(theta, p):
            """Rotate a point counterclockwise by a specified angle."""
            radians = np.radians(theta)
            rotation_matrix = np.array([[np.cos(radians), np.sin(radians)], [-np.sin(radians), np.cos(radians)]])
            return np.dot(rotation_matrix, p)

        def change_corner(cs, change):  # corners = cs
            new_cs = np.zeros((4, 2))
            new_cs[0] = cs[0] + (cs[0] - cs[1]) / np.linalg.norm((cs[1] - cs[0])) * change
            new_cs[0] += (cs[0] - cs[3]) / np.linalg.norm((cs[3] - cs[0])) * change

            new_cs[1] = cs[1] + (cs[1] - cs[0]) / np.linalg.norm((cs[1] - cs[0])) * change
            new_cs[1] += (cs[1] - cs[2]) / np.linalg.norm((cs[2] - cs[1])) * change

            new_cs[2] = cs[2] + (cs[2] - cs[3]) / np.linalg.norm((cs[2] - cs[3])) * change
            new_cs[2] += (cs[2] - cs[1]) / np.linalg.norm((cs[2] - cs[1])) * change

            new_cs[3] = cs[3] + (cs[3] - cs[2]) / np.linalg.norm((cs[2] - cs[3])) * change
            new_cs[3] += (cs[3] - cs[0]) / np.linalg.norm((cs[3] - cs[0])) * change
            return new_cs

        # Calculate current direction
        current_direction = round(get_direction(np.mean(corners, axis=0), (corners[0] + corners[1]) / 2)) % 360
        if input_current_direction is not None and abs(input_current_direction - current_direction) > 2:
            print('Warning: correcting the view area by:', input_current_direction - current_direction)
            angle += input_current_direction

        # Zoom
        current_view_area_edge_length = np.linalg.norm(corners[1] - corners[0]) * 11.13 * 1e4
        step_change_of_view_zoom = 0.5 * (altitude - current_view_area_edge_length) / 11.13 / 1e4
        zoom_corners = change_corner(corners, step_change_of_view_zoom)

        # Check boundaries after zoom
        if not (all(gps_botm_left[0] < zoom_corners[:, 0]) and all(zoom_corners[:, 0] < gps_top_right[0]) and all(gps_botm_left[1] < zoom_corners[:, 1]) and all(zoom_corners[:, 1] < gps_top_right[1])):
            return np.array(corners), current_direction
        else:
            corners = zoom_corners

        # Rotate
        mean_im_coords = np.mean(corners, axis=0)
        centered_corners = corners - mean_im_coords
        rotated_corners = mean_im_coords + np.array([rotation_anticlock(-angle, corner) for corner in centered_corners])

        # Check boundaries after rotate
        if not (all(gps_botm_left[0] < rotated_corners[:, 0]) and all(rotated_corners[:, 0] < gps_top_right[0]) and all(gps_botm_left[1] < rotated_corners[:, 1]) and all(rotated_corners[:, 1] < gps_top_right[1])):
            return np.array(corners), current_direction
        else:
            corners = rotated_corners

        # Move forward
        move_corners = move_view_corner_forward(corners, distance)

        # Check boundaries after move
        if all(gps_botm_left[0] < move_corners[:, 0]) and all(move_corners[:, 0] < gps_top_right[0]) and all(gps_botm_left[1] < move_corners[:, 1]) and all(move_corners[:, 1] < gps_top_right[1]):
            return move_corners, (current_direction + angle) % 360

        return corners, (current_direction + angle) % 360
    
    def haversine(self, coord1, coord2):
        # Convert latitude/longitude from degrees to radians
        lat1, lon1 = map(math.radians, coord1)
        lat2, lon2 = map(math.radians, coord2)

        # Haversine formula
        dlon = lon2 - lon1
        dlat = lat2 - lat1
        a = math.sin(dlat / 2)**2 + math.cos(lat1) * math.cos(lat2) * math.sin(dlon / 2)**2
        c = 2 * math.asin(math.sqrt(a))

        # Earth radius in meters
        r = 6371000  
        distance = r * c

        return distance
    

    def teacher_action(self, obs, ended, corners, directions, view_point=None):
        """
        Extract teacher actions into variable.
        :param obs: The observation.
        :param ended: Whether the action seq is ended
        :return:
        """

        teacher_a = [['0', '0'] for x in range(len(obs))]
        progress = np.zeros((len(obs), 1), dtype=np.float32)
        for i in range(len(obs)):
            current_pos = np.mean(corners[i], axis=0)

            # -------- calculate the progress (iou) --------   
            iou = compute_inscribed_circle_iou(corners[i], obs[i]['gt_path_corners'][-1])
            progress[i] = np.float32(iou)  #(np.float32(iou) > self.args.iou_thresheld)

            # -------- find teacher altitude --------
            min_dis = float('inf')  # initialize minimum distance
            closest_step_index = -1  # initialize closest step index

            # Traverse gt_path_corners in reverse order
            for j, gt_corner in enumerate(reversed(obs[i]['gt_path_corners'])):
                gt_pos = np.mean(gt_corner, axis=0)
                dis_to_current = np.linalg.norm(gt_pos - current_pos)
                temp_idx = len(obs[i]['gt_path_corners']) - 1 - j
                if (view_point[i][temp_idx] == True):
                    continue
                if dis_to_current + 1e-7 < min_dis:
                    min_dis = dis_to_current
                    closest_step_index = len(obs[i]['gt_path_corners']) - 1 - j  # original index

            # if ended[i] or progress[i] >= self.args.iou_thresheld:
            #     continue

            # # -------- find teacher altitude --------
            start_altitude = np.linalg.norm(obs[i]['gt_path_corners'][0][0] - obs[i]['gt_path_corners'][0][1])
            end_altitude = np.linalg.norm(obs[i]['gt_path_corners'][-1][0] - obs[i]['gt_path_corners'][-1][1])
            total_distance = self.haversine(np.mean(obs[i]['gt_path_corners'][0], axis=0),np.mean(obs[i]['gt_path_corners'][-1], axis=0))
            move_distance = self.haversine(np.mean(obs[i]['gt_path_corners'][0], axis=0),current_pos)
            if total_distance == 0:
                alpha = 1
            else:
                alpha = round(move_distance / total_distance,1)
            if progress[i] > 0.1:
                alpha = 1 
            current_altitude = start_altitude + (end_altitude - start_altitude) * (alpha / max(1.0, alpha))
            teacher_a[i][1] = float((current_altitude * 11.13 * 1e4 - 10) / (650 - 10))

            # if ended[i] or progress[i] >= self.args.iou_thresheld:
            #     continue

            #     continue
    
            # -------- find teacher next_pos --------

            teacher_point = np.mean(obs[i]['gt_path_corners'][closest_step_index], axis=0)
            line = [current_pos,teacher_point]

            # if self.feedback == 'student':
            #     # -------- find teacher next_pos --------
            #     # shortest path, from current location to destination
            #     # -------- find teacher next_pos --------

            # shortest path

            view_point[i][closest_step_index] =True
            goal_corner_center = np.mean(obs[i]['gt_path_corners'][-1], axis=0)
            polygon = corners[i]
            shapely_poly = shapely.geometry.Polygon(polygon)

            # in teacher forcing learning, the trajectory will be followed step by step
            intersection_line = []

            shapely_line = shapely.geometry.LineString(line)
            # Compute intersection
            intersection = shapely_poly.intersection(shapely_line)
            # Extract coordinates by geometry type
            if intersection.is_empty:
                print("No intersection found.")
            else:
                if intersection.geom_type == 'LineString':
                    intersection_line = list(intersection.coords)
                elif intersection.geom_type == 'MultiLineString':
                    intersection_line = [coord for line_string in intersection.geoms for coord in line_string.coords]


            if intersection_line == []:
                print(line, closest_step_index)

            min_distance = 1
            closest_point = None
            # Convert intersection_line to numpy array for vectorized distance calculation
            intersection_array = np.array(intersection_line)
            # Compute distances from all intersection points to goal_corner_center
            distances = np.linalg.norm(intersection_array - goal_corner_center, axis=1)
            # Find index of minimum distance
            min_index = np.argmin(distances)
            # Update minimum distance and closest point
            if distances[min_index] < min_distance:
                min_distance = distances[min_index]
                closest_point = intersection_array[min_index]

            if closest_point is not None:
                teacher_a[i][0] = closest_point

    
            _net_next_pos = 1e5 * (teacher_a[i][0] - current_pos)
            _net_y = (1e5 * ((corners[i][0] + corners[i][1]) / 2 - current_pos))
            _net_x = (1e5 * ((corners[i][1] + corners[i][2]) / 2 - current_pos))

            A = np.asmatrix([[_net_x[0], _net_y[0]], [_net_x[1], _net_y[1]]])
            b = np.asmatrix([_net_next_pos[0], _net_next_pos[1]]).T
            r = np.linalg.solve(A, b)
            gt_next_pos_ratio = [r[0, 0], r[1, 0]]

            if max(gt_next_pos_ratio) > 1.1:
                print('greater 1:',teacher_a[i][0])

            max_of_gt_next_pos_ratio = max(abs(gt_next_pos_ratio[0]), abs(gt_next_pos_ratio[1]), 1)  # in [-1,1]
            gt_next_pos_ratio[0] /= max_of_gt_next_pos_ratio
            gt_next_pos_ratio[1] /= max_of_gt_next_pos_ratio

            teacher_a[i][0] = np.array(gt_next_pos_ratio, dtype=np.float32)
            
        return teacher_a, progress, view_point


    def gps_to_img_coords(self, gps, gps_botm_left, gps_top_right, lat_ratio):
        return int(round((gps[1] - gps_botm_left[1]) / lat_ratio)), int(round((gps_top_right[0] - gps[0]) / lat_ratio))
    
    def create_detectron2_instances(self, obs, full_features):
        """
        Build Detectron2 batch_inputs dict from observations and visual features.

        Args:
            obs: list of observation dicts containing 'instances' and 'current_view'.
            full_features: visual token tensor [B, H*W, C].

        Returns:
            batch_inputs dict with 'features', 'images_whwh', and 'instances'.
        """
        
        all_instances = []
        for ob in obs:
            instances = ob['instances']
            all_instances.append(instances.to(self.args.device_id))

        seq_len = full_features.shape[1]
        res_h_w = int(round(math.sqrt(seq_len)))
        if res_h_w * res_h_w != seq_len:
            raise ValueError(
                'full_features must be a square spatial grid, got {} tokens'.format(seq_len)
            )
        images_whwh = list()
        for ob in obs:
            h, w = ob['current_view'].shape[:2]
            images_whwh.append(torch.tensor([w, h, w, h], dtype=torch.float32, device=self.args.device_id))
        images_whwh = torch.stack(images_whwh)
        name_to_id = {name.lower(): idx for idx, name in enumerate(object_list)}
        des_object_ids = []
        for ob in obs:
            des_name = str(ob.get('des_object_name', '')).strip().lower()
            des_object_ids.append(name_to_id.get(des_name, len(object_list) - 1))
        batch_inputs = {
            'features':[full_features.reshape(full_features.shape[0], res_h_w, res_h_w, -1).permute(0,3,1,2)],
            'images_whwh':images_whwh,
            'instances':all_instances,
            'des_object_ids':torch.tensor(des_object_ids, dtype=torch.long),
        }
        return batch_inputs

    def rollout(self, train_ml=None, not_in_train=False, is_collect_dataset=False, nss_w=0, **kwargs):
        obs = self.env._get_obs(t=0, not_in_train=not_in_train, img_aug=self.img_aug, feedback=self.feedback)
        batch_size = len(obs)
        view_point = []
        for i in range(len(obs)):
            each_view = [True if j == 0  else False for j in range(len(obs[i]['gt_path_corners'])) ]
            view_point.append(each_view)

        # -------------------------------------------------------------------------------------- #
        # # Language input
        # -------------------------------------------------------------------------------------- #
        lang_inputs = []
        for i, ob in enumerate(obs):
            lang_inputs.append(ob['instructions'].lower())

        encoding = self.tokenizer(lang_inputs, padding=True, return_tensors="pt")
        input_ids = encoding['input_ids'].to(self.args.device_id)
        attention_mask = encoding['attention_mask'].to(self.args.device_id)
        lang_features = self.lang_model(input_ids, attention_mask)

            
        # Record starting points of the current batch
        current_view_corners = [np.array(ob['gt_path_corners'][0]) for ob in obs]
        current_directions = [np.array(ob['starting_angle']) for ob in obs]
        direction_t = torch.from_numpy(np.array(current_directions))
        traj = [defaultdict(list) for ob in obs]
        for i, ob in enumerate(obs):
            traj[i]['instr_id'] = ob['map_name'] + '__' + ob['route_index']
            rounds = lang_inputs[i].split('[QUE]')
            remove = 0
            for r in rounds:
                if 'Yes' in r[0:5]:
                    remove += 1
            traj[i]['num_dia'] = len(rounds) - remove
            # print('gt path cornaers:',np.array(ob['gt_path_corners']).shape)
            traj[i]['path_corners'] = [(np.array(ob['gt_path_corners'][0]), ob['starting_angle'])]
            traj[i]['gt_path_corners'] = ob['gt_path_corners']
            traj[i]['des_object_name'] = ob['des_object_name']

        # for multi path strategy
        is_show = self.args.is_show
        if self.args.inference == True and is_show:
            use_multi_traj = True
        else:
            use_multi_traj = False
        if use_multi_traj:
            multi_traj = traj.copy()

        # Initialization the finishing status
        ended = np.array([False] * batch_size)

        # Init the logs
        navigation_loss = torch.tensor(0.0).to(self.args.device_id)
        detect_loss = torch.tensor(0.0).to(self.args.device_id)
        obj_sel_sums = {'topk_hit': 0, 'topk_pos': 0,
                        'margin_sum': 0.0, 'pos_score_sum': 0.0,
                        'neg_score_sum': 0.0, 'loss_sum': 0.0,
                        'cov_hit': 0, 'cov_total': 0}
        obj_sel_n = 0
        input = {
            'directions': deque(maxlen=self.args.use_history_len),
            'frames': deque(maxlen=self.args.use_history_len),
            'pos': deque(maxlen=self.args.use_history_len),
            'lenths': [0 for _ in range(batch_size)],
            'lang': lang_features,
            'lang_mask': attention_mask,
            'full_actions': [],
            'full_progress': []
        }

        # -------------------------------------------------------------------------------------- #
        # begin iteration;
        # -------------------------------------------------------------------------------------- #
        for t in range(self.args.max_action_len):
            # -------------------------------------------------------------------------------------- #
            # # collect dataset
            # -------------------------------------------------------------------------------------- #
            if is_collect_dataset:
                for  ob in obs:
                    assert (ob['view_obj_bbox'][:, 2:] >= ob['view_obj_bbox'][:, :2]).all()

                    name = '{}_{}_{}'.format(ob['map_name'], ob['route_index'], str(t))
                    self.collect_dataset[name] = {
                        'view_obj_bbox': (ob['view_obj_bbox']).tolist(),
                        'view_obj_cls': ob['view_obj_cls'].tolist(),
                    }
                   
            # -------------------------------------------------------------------------------------- #
            # # image input
            # -------------------------------------------------------------------------------------- #
            ################################################
            # Extract current_view images from obs and convert BGR -> RGB, NHWC -> NCHW
            images = np.array([ob['current_view'] for ob in obs], dtype=np.float32)
            images = images[:, :, :, ::-1]
            images = images.transpose(0, 3, 1, 2)
            images = np.ascontiguousarray(images)

            # [4, 49, 768]
            im_feature, full_features, spatial_features = self.vision_model(
                torch.from_numpy(images).to(self.args.device_id)
            )
            # print('im_feature:',im_feature.shape)
            
            # -------------------------------------------------------------------------------------- #
            # # direction input
            # -------------------------------------------------------------------------------------- #
            # direction embeddings;
            current_direct = direction_t.view(-1, 1).to(self.args.device_id)
            direction = torch.concat([torch.sin(current_direct / 180 * np.pi), torch.cos(current_direct / 180 * np.pi)], dim=1)

            # -------------------------------------------------------------------------------------- #
            # # action prediction
            # -------------------------------------------------------------------------------------- #
            input['lenths'] = [input['lenths'][i] + 1 if (not ended[i] and input['lenths'][i] < self.args.use_history_len) else input['lenths'][i] for i in range(len(obs))]

            # current postion, used for the graph aware attention, like duet;
            # [bs, 2] reletive pos from start point, at time t;
            pos_tensor = []
            for i in range(len(obs)):
                pos_tensor.append((np.mean(traj[i]['path_corners'][0][0], axis=0) - np.mean(current_view_corners[i], axis=0)) / 0.001)
            pos_tensor = np.array(pos_tensor, dtype=np.float32)
            input['pos'].append(pos_tensor)

            input['frames'].append(full_features)
            input['directions'].append(direction)

            # -------------------------------------------------------------------------------------- #
            # # Get ground truth
            # -------------------------------------------------------------------------------------- #
            if not 'test' in self.env_name:
                # Get ground truth
                target, gt_progress,view_point = self.teacher_action(obs, ended, current_view_corners,  current_directions,view_point=view_point)  # Retrun gt action for every batch that have not reached the end
            else:
                target, gt_progress = None, None

            if not self.prepare_dataset:
                batch_inputs =  self.create_detectron2_instances(obs, full_features)

                input['full_actions'].append(target)
                input['full_progress'].append(gt_progress)

                batch_navigation_loss, bbox_output, position_output, direction_g, im_feature_g = self.action_model(
                    directions=input['directions'],
                    frames=input['frames'],
                    pos=input['pos'],
                    lenths=input['lenths'],
                    lang=input['lang'],
                    lang_mask=input['lang_mask'],
                    object_cond_topk=getattr(self, 'current_anneal_topk', self.args.object_cond_topk),
                    timestep=t,
                    batch_inputs=batch_inputs,
                    target=input['full_actions'],
                    gt_progress=input['full_progress'],
                    use_detect=self.use_detect,
                    lang_inputs=lang_inputs,
                )

                obj_stats = getattr(
                    self.action_model.detection_action_model, 'last_obj_sel_stats', None)
                if self.use_detect and obj_stats is not None and obj_stats['n'] > 0:
                    for key in obj_sel_sums:
                        obj_sel_sums[key] += obj_stats[key]
                    obj_sel_n += obj_stats['n']
                
                # update them
                # Dense features are only used for the current step; history stores compact 49-token features
                input['frames'][-1] = full_features
                input['directions'][-1] = direction_g
                #     print('frames:',idx, kk.shape)
            else:
                position_output = torch.randn(len(obs),4).to(self.args.device_id) * 0

            # input['object'][-1] = object_embeding
            pred_next_pos_ratio = position_output[:, 0:2]
            pred_altitude = position_output[:, 2]
            pred_progress = position_output[:, 3]

            #################### deal output
            # Predicted progress
            pred_progress = torch.clip(pred_progress,0,1)
            # Predicted altitude
            pred_altitude = torch.clip(pred_altitude,0,1)
            # Predicted waypoint
            max_of_a_t_next_pos_ratio = torch.max(torch.abs(pred_next_pos_ratio), torch.tensor(1.0))
            pred_next_pos_ratio = pred_next_pos_ratio / max_of_a_t_next_pos_ratio
  
            a_t_next_pos_ratio = pred_next_pos_ratio.cpu().detach().numpy()
            a_t_altitude = pred_altitude.cpu().detach().numpy()
            pred_progress_t = pred_progress.cpu().detach().numpy()

            
            # -------------------------------------------------------------------------------------- #
            # # calculate loss
            # -------------------------------------------------------------------------------------- #
            if not not_in_train and not self.prepare_dataset:
                ## detection task: bbox loss
                
                if self.use_detect:
                    detect_loss += bbox_output
                    if torch.isnan(bbox_output):
                        print('bbox_cls_loss is NaN! ', bbox_output)

                navigation_loss += batch_navigation_loss
          

            # # -------------------------------------------------------------------------------------- #
            # # # plot object detection results
            # # -------------------------------------------------------------------------------------- #
            # if self.args.inference == True and self.use_detect:
            #     # select_data = '{}_{}'.format('647','0_2')
            #     if self.args.inference == True and not 'test' in self.env_name:
            #     # if True:


            # -------------------------------------------------------------------------------------- #
            # Log the trajectory
            # -------------------------------------------------------------------------------------- #
            is_test_env = 'test' in self.env_name

            for i, ob in enumerate(obs):
                if ended[i]:
                    continue  # skip ended episodes

                # Append predicted action and progress
                traj[i]['actions'].append([a_t_next_pos_ratio[i],a_t_altitude[i]])
                traj[i]['progress'].append(pred_progress[i].item())

                # Append gt_actions and gt_progress for non-test splits
                if not is_test_env:
                    traj[i]['gt_actions'].append(target[i])
                    traj[i]['gt_progress'].append(gt_progress[i].item())

            # -------------------------------------------------------------------------------------- #
            # obtain the action and iteract with the simulator;
            # -------------------------------------------------------------------------------------- #
            if self.feedback == 'teacher':
                a_t = target
                pred_progress_t = gt_progress

            elif self.feedback == 'student':  # student
                a_t = [[a_t_next_pos_ratio[j], a_t_altitude[j]] for j in range(len(obs))]

                # for debug or get gt path
            else:
                sys.exit('Invalid feedback option')

            # # -------------------------------------------------------------------------------------- #
            # # obtain the action and iteract with the simulator;
            # # -------------------------------------------------------------------------------------- #
            # Interact with the simulator with actions
            for i in range(len(obs)):
                if pred_progress_t[i] >= self.args.iou_thresheld and self.feedback == 'teacher':
                    # Updated 'ended' list and make environment action
                    ended[i] = True
                    continue
                elif pred_progress_t[i] >= self.args.iou_thresheld and self.feedback == 'student':
                    # Updated 'ended' list and make environment action
                    ended[i] = True
                    continue
                elif t == self.args.max_action_len - 1:
                    ended[i] = True
                    continue

                # action: theta distance altitude;
                a_direction = (math.atan2(a_t[i][0][0], a_t[i][0][1]) / np.pi + 2) / 2 % 1
                a_distance = np.linalg.norm(a_t[i][0]) * (np.linalg.norm(current_view_corners[i][0] - current_view_corners[i][1]) / 2)  # * view_coner edge lenth
                a_altitude = a_t[i][1]
                

                new_current_view_corners, current_directions[i] = self.move_view_corners(
                    current_view_corners[i],
                    round(a_direction * 360),
                    a_distance,
                    # round(a_altitude * 360) + 40,
                    round(a_altitude * 640) + 10,
                    obs[i]['gps_botm_left'],
                    obs[i]['gps_top_right'],
                    current_directions[i])
                
                current_view_corners[i] = new_current_view_corners


            # Save trajectory output
            for i, ob in enumerate(obs):
                if not ended[i]:
                    traj[i]['path_corners'].append((current_view_corners[i], current_directions[i]))

                        # -------------------------------------------------------------------------------------- #
            # # record trajectory for multi path
            # -------------------------------------------------------------------------------------- #
            if use_multi_traj:
                for i, ob in enumerate(obs):
                    # Skip ended episodes
                    if ended[i]:
                        continue  
                    
                    ###############
                    multi_selected_position_output = position_output
                    multi_pred_next_pos_ratio = multi_selected_position_output[..., 0:2]
                    multi_pred_altitude = multi_selected_position_output[..., 2]
                    multi_conf = multi_selected_position_output[:, :, 3]
                    # predicted progress
                    arg_score_idx = torch.argmax(position_output[:, :, 4], dim=1)
                    batch_indices = torch.arange(batch_size, device=position_output.device)
                    selected_position_output = position_output[batch_indices, arg_score_idx, :]
                    pred_progress = selected_position_output[:, 3]
                    pred_progress = torch.clip(pred_progress,0,1)
                    # Predicted altitude
                    multi_pred_altitude = torch.clip(multi_pred_altitude,0,1)
                    # Predicted waypoint
                    multi_max_of_a_t_next_pos_ratio = torch.max(torch.abs(multi_pred_next_pos_ratio), torch.tensor(1.0))
                    multi_pred_next_pos_ratio = multi_pred_next_pos_ratio / multi_max_of_a_t_next_pos_ratio
                    # to numpy
                    multi_a_t_next_pos_ratio = multi_pred_next_pos_ratio.cpu().detach().numpy()
                    multi_a_t_altitude = multi_pred_altitude.cpu().detach().numpy()
                    multi_conf = multi_conf.cpu().detach().numpy()
                    # Append predicted action and progress
                    multi_traj[i]['actions'].append([multi_a_t_next_pos_ratio[i],multi_a_t_altitude[i],multi_conf[i]])
                    multi_traj[i]['progress'].append(pred_progress[i].item())

                    # Append gt_actions and gt_progress for non-test splits
                    if not is_test_env:
                        multi_traj[i]['gt_actions'].append(target[i])
                        multi_traj[i]['gt_progress'].append(gt_progress[i].item())


                    # ############

                    # for idx_query in range(multi_a_t[0][0].shape[1]):
                    #     # action: theta distance altitude;
                        
                    #     multi_new_current_view_corners, multi_current_directions = self.move_view_corners(
                    #         current_view_corners[i],
                    #         round(a_direction * 360),
                    #         a_distance,
                    #         # round(a_altitude * 360) + 40,
                    #         round(a_altitude * 640) + 10,
                    #         obs[i]['gps_botm_left'],
                    #         obs[i]['gps_top_right'],
                    #         current_directions[i])

                    #     multi_current_view_corners_list.append(multi_new_current_view_corners)
                    #     multi_current_directions_list.append(multi_current_directions)
                    # multi_traj[i]['path_corners'].append((np.stack(multi_current_view_corners_list,axis=0), np.stack(multi_current_directions_list,axis=0)))
                    # ############
                    multi_traj[i]['path_corners'].append((current_view_corners[i], current_directions[i]))
                    

            # when collecting dataset, run max_step_len to get the maxinimize object detect labels in case of different batch padding. 
            if is_collect_dataset:
                pass
            else:
                # Early exit if all ended   
                if ended.all():
                    break

            # -------------------------------------------------------------------------------------- #
            # # Update the status
            # -------------------------------------------------------------------------------------- #
            direction_t = torch.from_numpy(np.array(current_directions))
            obs = self.env._get_obs(corners=current_view_corners, directions=current_directions, t=t+1, not_in_train=not_in_train, img_aug=self.img_aug, feedback=self.feedback)  # get gt_obs


        # -------------------------------------------------------------------------------------- #
        # # total loss
        # -------------------------------------------------------------------------------------- #
        if train_ml is not None:
            total_loss = ( navigation_loss + detect_loss * self.detect_wight ) * train_ml / batch_size
            if self.feedback == 'teacher':
                self.teacher_loss += total_loss
            elif self.feedback == 'student':
                self.student_loss += total_loss
            else:
                assert False

            self.logs['navigation_loss'].append((navigation_loss * train_ml / batch_size).item())
            self.logs['detect_loss'].append(( (detect_loss * self.detect_wight) * train_ml / batch_size).item())
            self.logs['total_loss'].append(( (navigation_loss + detect_loss * self.detect_wight) * train_ml / batch_size).item())
            if obj_sel_n > 0:
                self.logs['object_sel_recall'].append(
                    obj_sel_sums['topk_hit'] / max(1, obj_sel_sums['topk_pos']))
                self.logs['object_sel_margin'].append(
                    obj_sel_sums['margin_sum'] / obj_sel_n)
                self.logs['object_sel_pos_score'].append(
                    obj_sel_sums['pos_score_sum'] / obj_sel_n)
                self.logs['object_sel_neg_score'].append(
                    obj_sel_sums['neg_score_sum'] / obj_sel_n)
                self.logs['object_sel_loss'].append(
                    obj_sel_sums['loss_sum'] / obj_sel_n)
                self.logs['object_sel_coverage'].append(
                    obj_sel_sums['cov_hit'] / max(1, obj_sel_sums['cov_total']))
                self.logs['object_sel_terms'].append(obj_sel_n)

        
        # -------------------------------------------------------------------------------------- #
        # # For inference. Visualization is saved.
        # -------------------------------------------------------------------------------------- #
        if self.args.inference and self.args.is_show and not 'test' in self.env_name:
            if use_multi_traj:
                self.plot_multi_traj(obs, multi_traj, not_in_train)
            else:
                self.plot_traj(obs, traj, not_in_train)
  
        return traj
    

    def get_loss(self, obs, position_output, pred_next_pos_ratio, pred_altitude, pred_progress, target, gt_progress):
        navigation_loss = 0

        target_pos = torch.tensor([t[0] for t in target]).to(self.args.device_id)
        target_altitude  = torch.tensor([t[1] for t in target]).to(self.args.device_id)
        gt_progress_gpu = torch.tensor(gt_progress[:, 0]).to(self.args.device_id)

        # Position loss
        loss_pos = self.position_loss(pred_next_pos_ratio, target_pos)
        # Heading angle (atan2) loss
        pred_angle = (torch.atan2(pred_next_pos_ratio[:, 0], pred_next_pos_ratio[:, 1]) / torch.pi + 2) / 2 % 1
        target_angle = (torch.atan2(pred_next_pos_ratio[:, 0], target_pos[:, 1]) / torch.pi + 2) / 2 % 1
        loss_pos_atan = self.position_loss(pred_angle, target_angle)
        # Altitude loss
        loss_altitude = self.position_loss(pred_altitude, target_altitude)
        # Progress loss
        loss_progress = self.progress_loss(pred_progress, gt_progress_gpu)
        # Sum loss terms
        navigation_loss += (loss_pos + loss_pos_atan + loss_altitude + loss_progress)

        # Check for NaN loss
        if torch.isnan(navigation_loss):
            print('navigation_loss is NaN! ', navigation_loss)

        return navigation_loss
    
    def plot_traj(self,obs, traj, not_in_train):
        for i in range(len(obs)):
            img = self.env.map_batch[obs[i]['map_name']].copy()
            ###############################################
            # Draw is not arrive the destination

            start_point_array = traj[i]['path_corners'][0][0]
            start_center = np.mean(start_point_array, axis=0)
            end_center = np.mean(traj[i]['path_corners'][-1][0], axis=0)
            start_angle = round(get_direction(start_center, (start_point_array[0] + start_point_array[1]) / 2) ) % 360
            
            relative_angle = round(get_direction(start_center, end_center) ) % 360
            move_angle  = (-start_angle + relative_angle + 360) % 360
            if traj[i]['gt_progress'][-1] >= self.args.iou_thresheld:
                long_text = "{}. start angle:{},relative angle:{},move angle:{}. Instruction: {}".format("Arrived",start_angle,relative_angle,move_angle,obs[i]['instructions'])
                put_multiline_text(img, long_text, (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
            else:
                # print("map name:{}, progress:{}".format(obs[i]['map_name'] + '_' + obs[i]['route_index'], traj[i]['gt_progress'][-1]),len(traj[i]['progress']))
                long_text = "{}. start angle:{},relative angle:{},move angle:{}. Instruction: {}".format("Not arrived",start_angle,relative_angle,move_angle,obs[i]['instructions'])
                put_multiline_text(img, long_text, (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

            # if traj[i]['gt_progress'][-1] >= self.args.iou_thresheld:
            #     long_text = "{}. start angle:{},relative angle:{},move angle:{}.".format("Arrived",start_angle,relative_angle,move_angle)
            #     put_multiline_text(img, long_text, (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
            #     # print("map name:{}, progress:{}".format(obs[i]['map_name'] + '_' + obs[i]['route_index'], traj[i]['gt_progress'][-1]),len(traj[i]['progress']))
            #     long_text = "{}. start angle:{},relative angle:{},move angle:{}.".format("Not arrived",start_angle,relative_angle,move_angle)
            #     put_multiline_text(img, long_text, (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

            
            # Draw destination aera
            color_point = (255, 165, 0)
            color_text = (255, 255, 255)
            
            start_color_arrow = (255,0,0)
            start_color_rectangle = (255,0,0)
            end_color_arrow = (51, 153, 255)
            end_color_rectangle = (51, 153, 255)
            mid_color_arrow = (255, 165, 0)
            mid_color_rectangle = (255, 255, 255)

            gt_color_rectangle = (0, 0, 255)
            gt_color_point = (0, 0, 255)
            j = -1
            if True:
                line_w = 5
                cv2.drawContours(img, [np.array(
                    [[self.gps_to_img_coords([traj[i]['gt_path_corners'][j][0][0], traj[i]['gt_path_corners'][j][0][1]], obs[i]['gps_botm_left'],
                                                obs[i]['gps_top_right'],
                                                obs[i]['lat_ratio'])],
                        [self.gps_to_img_coords([traj[i]['gt_path_corners'][j][1][0], traj[i]['gt_path_corners'][j][1][1]], obs[i]['gps_botm_left'],
                                                obs[i]['gps_top_right'],
                                                obs[i]['lat_ratio'])],
                        [self.gps_to_img_coords([traj[i]['gt_path_corners'][j][2][0], traj[i]['gt_path_corners'][j][2][1]], obs[i]['gps_botm_left'],
                                                obs[i]['gps_top_right'],
                                                obs[i]['lat_ratio'])],
                        [self.gps_to_img_coords([traj[i]['gt_path_corners'][j][3][0], traj[i]['gt_path_corners'][j][3][1]], obs[i]['gps_botm_left'],
                                                obs[i]['gps_top_right'],
                                                obs[i]['lat_ratio'])]])], 0, gt_color_rectangle, line_w)
                destination_coord = self.gps_to_img_coords(
                        np.mean(traj[i]['gt_path_corners'][j], axis=0),
                        obs[i]['gps_botm_left'],
                        obs[i]['gps_top_right'],
                        obs[i]['lat_ratio'])
                destination_coord = np.array(destination_coord, dtype=np.int32)
                cv2.circle(img, destination_coord, color=gt_color_point, thickness=-1, radius=10)

                #                                         obs[i]['gps_top_right'],
                #                                         obs[i]['lat_ratio']),
            
            ################################################
            for j in range(len(traj[i]['actions'])):
                # Draw the bounding box for view area.
                if j == 0:
                    color_rectangle = start_color_rectangle
                    line_w = 5
                elif j == len(traj[i]['actions']) - 1:
                    color_rectangle = end_color_rectangle
                    line_w = 5
                else:
                    color_rectangle = mid_color_rectangle
                    line_w = 1
                cv2.drawContours(img, [np.array(
                    [[self.gps_to_img_coords([traj[i]['path_corners'][j][0][0][0], traj[i]['path_corners'][j][0][0][1]], obs[i]['gps_botm_left'],
                                                obs[i]['gps_top_right'],
                                                obs[i]['lat_ratio'])],
                        [self.gps_to_img_coords([traj[i]['path_corners'][j][0][1][0], traj[i]['path_corners'][j][0][1][1]], obs[i]['gps_botm_left'],
                                                obs[i]['gps_top_right'],
                                                obs[i]['lat_ratio'])],
                        [self.gps_to_img_coords([traj[i]['path_corners'][j][0][2][0], traj[i]['path_corners'][j][0][2][1]], obs[i]['gps_botm_left'],
                                                obs[i]['gps_top_right'],
                                                obs[i]['lat_ratio'])],
                        [self.gps_to_img_coords([traj[i]['path_corners'][j][0][3][0], traj[i]['path_corners'][j][0][3][1]], obs[i]['gps_botm_left'],
                                                obs[i]['gps_top_right'],
                                                obs[i]['lat_ratio'])]])], 0, color_rectangle, line_w)
                
                # if j == 0 or j == len(traj[i]['actions']) - 1:
                cv2.putText(img, 'step: '+str(j),
                                self.gps_to_img_coords([traj[i]['path_corners'][j][0][0][0], traj[i]['path_corners'][j][0][0][1]], obs[i]['gps_botm_left'],
                                                        obs[i]['gps_top_right'],
                                                        obs[i]['lat_ratio']),
                                cv2.FONT_HERSHEY_SIMPLEX, 1, color_text, 1, cv2.LINE_AA)

                # Draw a line connecting the current aera center and the next aera center
                current_coord = self.gps_to_img_coords(
                    np.mean(traj[i]['path_corners'][j][0], axis=0),
                    obs[i]['gps_botm_left'],
                    obs[i]['gps_top_right'],
                    obs[i]['lat_ratio'])
                current_coord = np.array(current_coord, dtype=np.int32)
                cv2.circle(img, current_coord, color=color_point, thickness=-1, radius=10)

                if j == 0 or j == (len(traj[i]['actions']) - 1):
                    if j == 0:
                        current_color_arrow = start_color_arrow
                    if j == (len(traj[i]['actions']) - 1):
                        current_color_arrow = end_color_arrow

                    head_coord = self.gps_to_img_coords(
                        (traj[i]['path_corners'][j][0][0] + traj[i]['path_corners'][j][0][1])/2,
                        obs[i]['gps_botm_left'],
                        obs[i]['gps_top_right'],
                        obs[i]['lat_ratio'])
                    head_coord = np.array(head_coord, dtype=np.int32)
                    cv2.arrowedLine(img, current_coord, np.array((current_coord * 2 / 3 + np.array(head_coord) / 3), dtype=np.int32) , current_color_arrow, thickness = 4)
                    
                if j <= (len(traj[i]['actions']) - 1):
                    a_direction = (math.atan2(traj[i]['actions'][j][0][0], traj[i]['actions'][j][0][1]) / np.pi + 2) / 2 % 1
                    a_distance = np.linalg.norm(traj[i]['actions'][j][0]) * (
                        np.linalg.norm(traj[i]['path_corners'][j][0][0] - traj[i]['path_corners'][j][0][1]) / 2)  # * view_coner edge lenth
                    a_altitude = traj[i]['actions'][j][1]

                    next_coord, _ = self.move_view_corners(
                        traj[i]['path_corners'][j][0],
                        round(a_direction * 360),
                        a_distance,
                        # round(a_altitude * 360) + 40,
                        round(a_altitude * 640) + 10,
                        obs[i]['gps_botm_left'],
                        obs[i]['gps_top_right'])
                    

                    next_coord = self.gps_to_img_coords(
                        np.mean(next_coord, axis=0),
                        obs[i]['gps_botm_left'],
                        obs[i]['gps_top_right'],
                        obs[i]['lat_ratio'])
                    cv2.arrowedLine(img, current_coord, next_coord, mid_color_arrow, thickness = 4)                        
                

            if not_in_train == True:
                save_path = '{}/pred_images/{}_{}_{}.jpg'.format(self.args.pred_dir, self.env_name,obs[i]['map_name'],obs[i]['route_index'])
                cv2.imwrite(save_path,img)
                # save_path = '{}/gt_images/{}_{}_{}.jpg'.format(self.args.pred_dir, self.env_name,obs[i]['map_name'],obs[i]['route_index'])
                

    def plot_multi_traj(self,obs, traj, not_in_train):
        for i in range(len(obs)):
            img = self.env.map_batch[obs[i]['map_name']].copy()
            ###############################################
            # Draw is not arrive the destination

            start_point_array = traj[i]['path_corners'][0][0]
            start_center = np.mean(start_point_array, axis=0)
            end_center = np.mean(traj[i]['path_corners'][-1][0], axis=0)
            start_angle = round(get_direction(start_center, (start_point_array[0] + start_point_array[1]) / 2) ) % 360
            
            relative_angle = round(get_direction(start_center, end_center) ) % 360
            move_angle  = (-start_angle + relative_angle + 360) % 360
            if traj[i]['gt_progress'][-1] >= self.args.iou_thresheld:
                long_text = "{}. start angle:{},relative angle:{},move angle:{}. Instruction: {}".format("Arrived",start_angle,relative_angle,move_angle,obs[i]['instructions'])
                put_multiline_text(img, long_text, (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
            else:
                # print("map name:{}, progress:{}".format(obs[i]['map_name'] + '_' + obs[i]['route_index'], traj[i]['gt_progress'][-1]),len(traj[i]['progress']))
                long_text = "{}. start angle:{},relative angle:{},move angle:{}. Instruction: {}".format("Not arrived",start_angle,relative_angle,move_angle,obs[i]['instructions'])
                put_multiline_text(img, long_text, (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)


            # Draw destination aera
            color_point = (255, 165, 0)
            color_text = (255, 255, 255)
            
            start_color_arrow = (255,0,0)
            start_color_rectangle = (255,0,0)
            end_color_arrow = (51, 153, 255)
            end_color_rectangle = (51, 153, 255)
            mid_color_arrow = (255, 165, 0)
            mid_color_rectangle = (255, 255, 255)

            gt_color_rectangle = (0, 0, 255)
            gt_color_point = (0, 0, 255)
            j = -1
            if True:
                line_w = 5
                cv2.drawContours(img, [np.array(
                    [[self.gps_to_img_coords([traj[i]['gt_path_corners'][j][0][0], traj[i]['gt_path_corners'][j][0][1]], obs[i]['gps_botm_left'],
                                                obs[i]['gps_top_right'],
                                                obs[i]['lat_ratio'])],
                        [self.gps_to_img_coords([traj[i]['gt_path_corners'][j][1][0], traj[i]['gt_path_corners'][j][1][1]], obs[i]['gps_botm_left'],
                                                obs[i]['gps_top_right'],
                                                obs[i]['lat_ratio'])],
                        [self.gps_to_img_coords([traj[i]['gt_path_corners'][j][2][0], traj[i]['gt_path_corners'][j][2][1]], obs[i]['gps_botm_left'],
                                                obs[i]['gps_top_right'],
                                                obs[i]['lat_ratio'])],
                        [self.gps_to_img_coords([traj[i]['gt_path_corners'][j][3][0], traj[i]['gt_path_corners'][j][3][1]], obs[i]['gps_botm_left'],
                                                obs[i]['gps_top_right'],
                                                obs[i]['lat_ratio'])]])], 0, gt_color_rectangle, line_w)
                destination_coord = self.gps_to_img_coords(
                        np.mean(traj[i]['gt_path_corners'][j], axis=0),
                        obs[i]['gps_botm_left'],
                        obs[i]['gps_top_right'],
                        obs[i]['lat_ratio'])
                destination_coord = np.array(destination_coord, dtype=np.int32)
                cv2.circle(img, destination_coord, color=gt_color_point, thickness=-1, radius=10)


            for j in range(len(traj[i]['actions'])):
                # Draw the bounding box for view area.
                if j == 0:
                    color_rectangle = start_color_rectangle
                    line_w = 5
                elif j == len(traj[i]['actions']) - 1:
                    color_rectangle = end_color_rectangle
                    line_w = 5
                else:
                    color_rectangle = mid_color_rectangle
                    line_w = 1
                cv2.drawContours(img, [np.array(
                    [[self.gps_to_img_coords([traj[i]['path_corners'][j][0][0][0], traj[i]['path_corners'][j][0][0][1]], obs[i]['gps_botm_left'],
                                                obs[i]['gps_top_right'],
                                                obs[i]['lat_ratio'])],
                        [self.gps_to_img_coords([traj[i]['path_corners'][j][0][1][0], traj[i]['path_corners'][j][0][1][1]], obs[i]['gps_botm_left'],
                                                obs[i]['gps_top_right'],
                                                obs[i]['lat_ratio'])],
                        [self.gps_to_img_coords([traj[i]['path_corners'][j][0][2][0], traj[i]['path_corners'][j][0][2][1]], obs[i]['gps_botm_left'],
                                                obs[i]['gps_top_right'],
                                                obs[i]['lat_ratio'])],
                        [self.gps_to_img_coords([traj[i]['path_corners'][j][0][3][0], traj[i]['path_corners'][j][0][3][1]], obs[i]['gps_botm_left'],
                                                obs[i]['gps_top_right'],
                                                obs[i]['lat_ratio'])]])], 0, color_rectangle, line_w)
                
                # if j == 0 or j == len(traj[i]['actions']) - 1:
                cv2.putText(img, 'step: '+str(j),
                                self.gps_to_img_coords([traj[i]['path_corners'][j][0][0][0], traj[i]['path_corners'][j][0][0][1]], obs[i]['gps_botm_left'],
                                                        obs[i]['gps_top_right'],
                                                        obs[i]['lat_ratio']),
                                cv2.FONT_HERSHEY_SIMPLEX, 1, color_text, 1, cv2.LINE_AA)

                # Draw a line connecting the current aera center and the next aera center
                current_coord = self.gps_to_img_coords(
                    np.mean(traj[i]['path_corners'][j][0], axis=0),
                    obs[i]['gps_botm_left'],
                    obs[i]['gps_top_right'],
                    obs[i]['lat_ratio'])
                current_coord = np.array(current_coord, dtype=np.int32)
                cv2.circle(img, current_coord, color=color_point, thickness=-1, radius=10)

                if j == 0 or j == (len(traj[i]['actions']) - 1):
                    if j == 0:
                        current_color_arrow = start_color_arrow
                    if j == (len(traj[i]['actions']) - 1):
                        current_color_arrow = end_color_arrow

                    head_coord = self.gps_to_img_coords(
                        (traj[i]['path_corners'][j][0][0] + traj[i]['path_corners'][j][0][1])/2,
                        obs[i]['gps_botm_left'],
                        obs[i]['gps_top_right'],
                        obs[i]['lat_ratio'])
                    head_coord = np.array(head_coord, dtype=np.int32)
                    cv2.arrowedLine(img, current_coord, np.array((current_coord * 2 / 3 + np.array(head_coord) / 3), dtype=np.int32) , current_color_arrow, thickness = 4)
                    
                if j <= (len(traj[i]['actions']) - 1):
                    traj[i]['actions'][j][0] = traj[i]['actions'][j][0].reshape(-1,2)
                    traj[i]['actions'][j][1] = traj[i]['actions'][j][1].reshape(-1,1)
                    arg_score_idx = None
                    if len(traj[i]['actions'][j]) == 3:
                        arg_score_idx = np.argmax(traj[i]['actions'][j][2], axis=-1)
                    query_len = traj[i]['actions'][j][0].shape[0]
                    for kk in range(query_len):
                        a_direction = (math.atan2(traj[i]['actions'][j][0][kk][0], traj[i]['actions'][j][0][kk][1]) / np.pi + 2) / 2 % 1
                        a_distance = np.linalg.norm(traj[i]['actions'][j][0][kk]) * (
                            np.linalg.norm(traj[i]['path_corners'][j][0][0] - traj[i]['path_corners'][j][0][1]) / 2)  # * view_coner edge lenth
                        a_altitude = traj[i]['actions'][j][1][kk][0]


                        next_coord, _ = self.move_view_corners(
                            traj[i]['path_corners'][j][0],
                            round(a_direction * 360),
                            a_distance,
                            # round(a_altitude * 360) + 40,
                            round(a_altitude * 640) + 10,
                            obs[i]['gps_botm_left'],
                            obs[i]['gps_top_right'])
                        
                        next_coord = self.gps_to_img_coords(
                            np.mean(next_coord, axis=0),
                            obs[i]['gps_botm_left'],
                            obs[i]['gps_top_right'],
                            obs[i]['lat_ratio'])
                        
                        if arg_score_idx is None:
                            cv2.arrowedLine(img, current_coord, next_coord, mid_color_arrow, thickness = 4) 
                        else:
                            cv2.arrowedLine(img, current_coord, next_coord, (192, 192, 192), thickness = 2) 
                

            if not_in_train == True:
                save_path = '{}/pred_images/{}_{}_{}.jpg'.format(self.args.pred_dir, self.env_name,obs[i]['map_name'],obs[i]['route_index'])
                cv2.imwrite(save_path,img)
                # save_path = '{}/gt_images/{}_{}_{}.jpg'.format(self.args.pred_dir, self.env_name,obs[i]['map_name'],obs[i]['route_index'])
    
    
def put_multiline_text(img, text, pos, font, font_scale, color, thickness, line_spacing=30):
    x, y = pos
    words = text.split(' ')
    lines = []
    current_line = ""

    for word in words:
        # Check if appending the next word exceeds image width
        (w, _), _ = cv2.getTextSize(current_line + " " + word, font, font_scale, thickness)
        if w < img.shape[1] - x:  # fits within boundary
            current_line += (" " + word) if current_line else word
        else:  # wrap to next line
            lines.append(current_line)
            current_line = word
    if current_line:
        lines.append(current_line)

    # Render text line by line
    for line in lines:
        (w, h), _ = cv2.getTextSize(line, font, font_scale, thickness)
        cv2.putText(img, line, (x, y), font, font_scale, color, thickness)
        y += h + line_spacing  # advance y-coordinate
