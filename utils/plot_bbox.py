import cv2
import numpy as np
import torch
from matplotlib import pyplot as plt

object_list = ['Fixed-wing Aircraft', 'Private Aircraft', 'Cargo Plane', 'Helicopter', 
                       'Passenger Vehicle', 'Private Car', 'Bus', 'Pickup Truck', 'Utility Truck',
                         'Truck', 'Cargo Truck', 'Truck w/Box', 'Truck Tractor', 'Trailer', 'Truck w/Flatbed', 
                         'Truck w/Liquid', 'Crane Truck', 'Railway Vehicle', 'Passenger Car', 'Cargo Car', 'Flat Car', 
                         'Tank car', 'Locomotive', 'Maritime Vessel', 'Motorboat', 'Sailboat', 'Tugboat', 'Barge', 
                         'Fishing Vessel', 'Ferry', 'Yacht', 'Container Ship', 'Oil Tanker', 'Engineering Vehicle', 
                         'Tower crane', 'Container Crane', 'Reach Stacker', 'Straddle Carrier', 'Mobile Crane', 'Dump Truck', 
                         'Haul Truck', 'Scraper/Tractor', 'Front loader/Bulldozer', 'Excavator', 'Cement Mixer', 'Ground Grader', 
                         'Hut/Tent', 'Shed', 'Building', 'Aircraft Hangar', 'Damaged Building', 'Facility', 'Construction Site', 'Vehicle Lot', 
                         'Helipad', 'Storage Tank', 'Shipping container lot', 'Shipping Container', 'Pylon', 'Tower','background']

def filter_predictions(outputs, batch_idx=0, threshold=0.7):
    """
    Filter detection predictions by confidence threshold and return separate components.

    Args:
        outputs: list of dicts, each containing an 'instances' key.
        batch_idx: batch index.
        threshold: confidence score threshold.

    Returns:
        boxes: filtered bounding boxes [N, 4]
        labels: filtered class labels [N]
        scores: filtered confidence scores [N]
    """
    instances = outputs[batch_idx]['instances']
    
    # Extract prediction fields
    scores = instances.scores
    pred_boxes = instances.pred_boxes.tensor  # convert to tensor
    pred_classes = instances.pred_classes
    
    # Filter by threshold
    keep = scores > threshold

    boxes = pred_boxes[keep]
    labels = pred_classes[keep]
    scores = scores[keep]
    
    return boxes, labels, scores

def unnormalize_bbox(bbox, img_size):
    """
    bbox: [cx, cy, w, h] (0~1)
    img_size: (width, height)
    """
    cx, cy, w, h = bbox
    w_pixels = w * img_size[0]
    h_pixels = h * img_size[1]
    xmin = (cx - w/2) * img_size[0]
    ymin = (cy - h/2) * img_size[1]
    xmax = xmin + w_pixels
    ymax = ymin + h_pixels
    return [xmin, ymin, xmax, ymax]

def nms_bbox(labels, boxes, scores, iou_thresh=0.5):
    import torchvision.ops as ops
    # Collect all predicted classes
    detections = torch.cat((boxes,  scores.unsqueeze(1), labels.unsqueeze(1)), 1)
    unique_labels = detections[:, -1].cpu().unique()

    labels_list, boxes_list, scores_list = [], [], []
    for c in unique_labels:
        # Filter detections for class c
        detections_class = detections[detections[:, -1] == c]

        # Apply torchvision NMS per class
        keep = ops.nms(
            detections_class[:, :4],
            detections_class[:, 4],
            iou_thresh
        )
        max_detections = detections_class[keep]
        # print(max_detections.shape)
        boxes_list.append(max_detections[:,:4])
        scores_list.append(max_detections[:,4])
        labels_list.append(max_detections[:,5])


    # print(boxes_list[0].shape)
    return torch.concat(boxes_list,dim=0), torch.concat(labels_list,dim=0), torch.concat(scores_list,dim=0)

def plot_detr_bbox_plt(images, obs, t, bbox_ouputs, save_path_prefix, select_data=None, threshold=0.7):
    for batch_idx in range(len(obs)):
        save_path = '{}_{}_{}_{}.jpg'.format(save_path_prefix,obs[batch_idx]['map_name'],obs[batch_idx]['route_index'],t)
        if select_data is None:
            pass
        else:
            if select_data in save_path:
                pass
            else:
                continue
        
        image = images[batch_idx,...].transpose(1,2,0)/255.
        image = np.clip(image,0,1)
        # print(image.shape,image.max())
        # print(outputs['pred_boxes'].shape)
        fig, ax = plt.subplots(1)
        ax.imshow(image)
        
        # Filter predictions
        boxes, labels, scores = filter_predictions(bbox_ouputs, batch_idx, threshold)

        for box, label, score in zip(boxes, labels, scores):
            # filter background
            if label == 60:
                continue

            # Coordinate conversion
            box = box.cpu().detach().numpy()
            xmin, ymin, xmax, ymax = box[0], box[1], box[2], box[3]
            
            # Create rectangle patch
            rect = plt.Rectangle(
                (xmin, ymin), xmax-xmin, ymax-ymin,
                linewidth=2, edgecolor='lime', facecolor='none'
            )
            ax.add_patch(rect)
            
            # Add class label
            class_names = object_list
            text = f"{class_names[int(label)]}: {score:.2f}"
            ax.text(xmin, ymin-5, text, 
                fontsize=8, color='white',
                bbox=dict(facecolor='lime', alpha=0.5))
        
        plt.axis('off')
        plt.show()

def plot_gt_bbox_plt(images, obs, t, bbox_ouputs, save_path_prefix, select_data=None, threshold=0.7):
    for batch_idx in range(images.shape[0]):
        save_path = '{}_{}_{}_{}.jpg'.format(save_path_prefix,obs[batch_idx]['map_name'],obs[batch_idx]['route_index'],t)
        if select_data is None:
            pass
        else:
            if select_data in save_path:
                pass
            else:
                continue
        
        image = images[batch_idx,...].transpose(1,2,0)/255.
        image = np.clip(image,0,1)
        # print(image.shape,image.max())
        # print(outputs['pred_boxes'].shape)
        fig, ax = plt.subplots(1)
        ax.imshow(image)
        
        # Extract ground-truth boxes and labels
        boxes, labels, scores = bbox_ouputs['pred_boxes'], bbox_ouputs['pred_logits'], np.ones_like(bbox_ouputs['pred_logits'])

        for box, label in zip(boxes, labels):
            
            # Coordinate conversion
            xmin, ymin, xmax, ymax = unnormalize_bbox(box.cpu().detach().numpy(), (image.shape[1], image.shape[0]))
            
            # Create rectangle patch
            rect = plt.Rectangle(
                (xmin, ymin), xmax-xmin, ymax-ymin,
                linewidth=2, edgecolor='lime', facecolor='none'
            )
            ax.add_patch(rect)
            
            # Add class label
            class_names = object_list
            text = f"{class_names[int(label)]}"
            ax.text(xmin, ymin-5, text, 
                fontsize=8, color='white',
                bbox=dict(facecolor='lime', alpha=0.5))
        
        plt.axis('off')
        plt.show()
