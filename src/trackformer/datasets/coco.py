# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved
"""
COCO dataset which returns image_id for evaluation.

Mostly copy-paste from https://github.com/pytorch/vision/blob/13b35ff/references/detection/coco_utils.py
"""

from collections import Counter
from copy import deepcopy

import torch
import torch.utils.data
import torchvision
from pycocotools import mask as coco_mask
import numpy as np
import transforms as T
from PIL import Image

class CocoDetection(torchvision.datasets.CocoDetection):

    fields = ["labels", "area", "iscrowd", "boxes", "track_ids", "masks"]

    def __init__(self,  img_folder, ann_file, transforms, norm_transforms,
                 return_masks=False, overflow_boxes=False, remove_no_obj_imgs=False,
                 min_num_objects=0, crop=False, shift=False):
        super(CocoDetection, self).__init__(img_folder, ann_file)
        self._transforms = transforms
        self._norm_transforms = norm_transforms
        self.prepare = ConvertCocoPolysToMask(return_masks, overflow_boxes)
        self.img_folder = img_folder
        self.ann_file = ann_file
        self.crop = crop
        self.shift = shift

        self.edge_distance = 5 

        annos_image_ids = [ann['image_id'] for ann in self.coco.loadAnns(self.coco.getAnnIds())]
            
        if remove_no_obj_imgs:
            self.ids = sorted(list(set(annos_image_ids)))

        counter = Counter(annos_image_ids)
        
        if min_num_objects:
            self.ids = [i for i in self.ids if counter[i] >= min_num_objects]

    def is_touching_edge(self, target):

        bboxes_xyxy = target['boxes']

        if bboxes_xyxy.shape[1] > 0:
            if self.dataset_type != 'moma':
                is_touching_edge = torch.stack(((bboxes_xyxy[:,0] <= self.edge_distance),(bboxes_xyxy[:,1] <= self.edge_distance), (bboxes_xyxy[:,2] >= self.target_size[1] - self.edge_distance), (bboxes_xyxy[:,3] >= self.target_size[0] - self.edge_distance)),axis=0).any(0)
            else:
                is_touching_edge = (bboxes_xyxy[:,3] >= self.target_size[0] - self.edge_distance)
        else:
            is_touching_edge = torch.zeros_like(target['track_ids']).bool()

        target['is_touching_edge'] = is_touching_edge
        target['is_touching_edge_orig'] = is_touching_edge

        return target

    def _getitem_from_id(self, image_id, framenb, random_state=None):
        img_raw, annotations = super(CocoDetection, self).__getitem__(image_id)
        print("image_id", image_id)
        # del annotations['segmentation']
        ANNOTS= deepcopy((annotations))
        if ANNOTS:
            for ann in ANNOTS:
                del ann['segmentation']
                print(ann)
        # target de base
        target = {
            'image_id': torch.tensor(self.ids[image_id]),
            'annotations': annotations,
            'framenb': torch.tensor(framenb),
            'dataset': self.dataset_type,
            'target_size': self.target_size,
        }

        # ctc_counter si disponible
        if len(annotations) > 0 and 'ctc_counter' in annotations[0]:
            target['ctc_counter'] = torch.tensor(annotations[0]['ctc_counter'])

        img_w_raw, img_h_raw = img_raw.size
        h, w = self.target_size[0].item(), self.target_size[1].item()

        # padding si nécessaire
        padding_width = max(self.target_size[1] - img_w_raw, 0)
        padding_height = max(self.target_size[0] - img_h_raw, 0)
        img = Image.new('RGB', (img_w_raw + padding_width, img_h_raw + padding_height), (0, 0, 0))
        img.paste(img_raw, (0, 0))
        img_w, img_h = img.size

        # crop et shift si activés
        if self.crop and self.RandomCrop.region is None:
            if self.shift and len(annotations) > 0:
                bbox_areas = torch.tensor([ann['bbox'][2] * ann['bbox'][3] for ann in annotations])
                self.shift_value = torch.sqrt(bbox_areas).mean() / 2
                self.shift_value *= np.power(100 / bbox_areas.shape[0], 1 / 3)
                self.img_w, self.img_h = img_w, img_h
                self.num_cells = bbox_areas.shape[0]

            if len(annotations) > 0 and (img_w > w or img_h > h):
                bbox_centers = torch.tensor([[ann['bbox'][0] + ann['bbox'][2] // 2,
                                              ann['bbox'][1] + ann['bbox'][3] // 2]
                                             for ann in annotations])
                if torch.rand(1) < 0.9:
                    random_index = torch.randint(0, len(bbox_centers), (1,))[0]
                    bbox_center = bbox_centers[random_index]
                    i, j = bbox_center[0].item() - h // 2, bbox_center[1].item() - w // 2
                    if torch.rand(1) < 0.2:
                        i += torch.randint(-w // 2, w // 2, (1,)).item()
                        j += torch.randint(-h // 2, h // 2, (1,)).item()
                        self.shift_value /= 2
                else:
                    i = torch.randint(0, max(img_h - h, 1), (1,)).item()
                    j = torch.randint(0, max(img_w - w, 1), (1,)).item()

                # correction pour rester dans l'image
                i = max(0, min(i, img_h - h))
                j = max(0, min(j, img_w - w))
            else:
                i, j, h, w = 0, 0, min(img_h, h), min(img_w, w)

            self.RandomCrop.region = [j, i, h, w]

        # crop final
        img = img.crop((0, 0, img_w_raw, img_h_raw))

        # préparation masks et bboxes
        img, target = self.prepare(img, target, self.RandomCrop)

        # transformations
        if self._transforms is not None:
            img, target = self._transforms(img, target)

        # check shapes
        if len(target['boxes']) != len(target['flexible_divisions']):
            target['flexible_divisions'] = torch.zeros((len(target['boxes']),))  # fallback

        target = self.is_touching_edge(target)

        # normalisation
        img, target = self._norm_transforms(img, target)

        return img, target


def convert_coco_poly_to_mask(segmentations, height, width, crop_region):
    if crop_region is not None:
        height, width = crop_region[-2:]

    masks = torch.zeros((len(segmentations), height, width), dtype=torch.uint8)
    for pidx, polygons in enumerate(segmentations):
        if isinstance(polygons, dict):
            if crop_region is not None:
                raise NotImplementedError
            rles = {'size': polygons['size'],
                    'counts': polygons['counts'].encode(encoding='UTF-8')}
            masks[pidx] = torch.from_numpy(coco_mask.decode(rles)[:,:,0])
        else:
            assert len(polygons) == 1
            polygon = polygons[0]

            if crop_region is not None:
                adjusted_polygon = []

                for poly in polygon:

                    adjusted_poly = []
                    for i in range(0, len(poly), 2):
                        adjusted_x = poly[i] - crop_region[1]
                        adjusted_y = poly[i+1] - crop_region[0]
                        adjusted_poly.extend([adjusted_x, adjusted_y])

                    adjusted_polygon.append(adjusted_poly)

                polygon = adjusted_polygon

            rles = coco_mask.frPyObjects(polygon, height, width)

            masks[pidx] = torch.from_numpy(coco_mask.decode(rles)[:,:,0])
    return masks


class ConvertCocoPolysToMask(object):
    def __init__(self, return_masks=False, overflow_boxes=False):
        self.return_masks = return_masks
        self.overflow_boxes = overflow_boxes

    def __call__(self, image, target, RandomCrop):
        w, h = image.size

        anno = target.pop("annotations", [])
        # On ignore les objets crowd
        anno = [obj for obj in anno if 'iscrowd' not in obj or obj['iscrowd'] == 0]

        # empty flag
        empty = anno[0]['empty'] if len(anno) > 0 and 'empty' in anno[0] else True

        # boxes
        if not empty:
            boxes = torch.as_tensor([obj["bbox"] for obj in anno], dtype=torch.float32)
            # x,y,w,h -> x,y,x,y
            boxes[:, 2:4] += boxes[:, :2]
            if not self.overflow_boxes:
                boxes[:, 0::2].clamp_(min=0, max=w)
                boxes[:, 1::2].clamp_(min=0, max=h)
            # check
            assert ((boxes[:, 3] > boxes[:, 1]) & (boxes[:, 2] > boxes[:, 0])).all(), 'Boxes are not correct in coco.py'
        else:
            boxes = torch.zeros((0, 4), dtype=torch.float32)

        target["boxes"] = boxes

        # masks
        if self.return_masks:
            if not empty and 'segmentation' in anno[0]:
                segmentations = [[obj["segmentation"]] for obj in anno]
                masks = convert_coco_poly_to_mask(segmentations, h, w, RandomCrop.region)
                target["masks"] = torch.stack((masks, torch.zeros_like(masks)), dim=1)
                target["masks_orig"] = target["masks"].clone()
            else:
                target["masks"] = torch.zeros((0, h, w), dtype=torch.float32)
                target["masks_orig"] = target["masks"].clone()
        elif 'masks' in target:
            target.pop('masks')

        # autres champs
        if not empty:
            track_ids = torch.tensor([obj["track_id"] for obj in anno], dtype=torch.int64)
            classes = torch.tensor([obj["category_id"] for obj in anno], dtype=torch.int64)
            classes = torch.stack((classes, 2 * torch.ones_like(classes)), dim=1) - 1
            area = torch.tensor([obj["area"] for obj in anno], dtype=torch.float32)
            iscrowd = torch.tensor([obj.get("iscrowd", 0) for obj in anno], dtype=torch.int64)
        else:
            track_ids = torch.zeros((0,), dtype=torch.int64)
            classes = torch.zeros((0, 2), dtype=torch.int64)
            area = torch.zeros((0,), dtype=torch.float32)
            iscrowd = torch.zeros((0,), dtype=torch.int64)

        target['track_ids'] = track_ids
        target['flexible_divisions'] = torch.zeros_like(track_ids).bool()
        target['track_ids_orig'] = track_ids.clone()
        target['flexible_divisions_orig'] = torch.zeros_like(track_ids).bool()
        target["labels"] = classes
        target["labels_orig"] = classes.clone()
        target["area"] = area
        target["iscrowd"] = iscrowd
        target["size"] = torch.as_tensor([int(h), int(w)])
        target["orig_size"] = torch.as_tensor([int(h), int(w)])
        target["empty"] = torch.tensor(empty)
        target["boxes_orig"] = target["boxes"].clone()

        # duplication des boxes pour compatibilité avec ton code existant

        # if boxes.numel() > 0:
        #     print("DBG-MASK BEFORE DUP boxes.shape", boxes.shape, "boxes[:,:4] sample:",
        #           boxes[:min(3, boxes.shape[0]), :4])
        # else:
        #     print("DBG-MASK BEFORE DUP no boxes")


        if boxes.numel() > 0:
            target['boxes'] = torch.cat((boxes, torch.zeros_like(boxes)), dim=1)
        else:
            target['boxes'] = torch.zeros((0, 8), dtype=torch.float32)

        # print("DBG-MASK AFTER DUP boxes.shape", target['boxes'].shape)
        # show last column values for a few rows
        # if target['boxes'].numel() > 0:
        #     print("DBG-MASK AFTER DUP boxes[:, -1] unique:", torch.unique(target['boxes'][:, -1]))
        #     print("DBG-MASK AFTER DUP boxes sample rows:", target['boxes'][:min(6, target['boxes'].shape[0])])

        # crop si dataset 2D
        if target.get('dataset', None) == '2D':
            image, target = RandomCrop(image, target)

        target.pop('dataset', None)

        return image, target


def make_coco_transforms_cells(image_set):
    normalize = T.Compose([
        T.ToTensor(),
        T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    if image_set == 'train':
        transforms = [
            T.RandomGaussianBlur(),
            T.RandomGaussianNoise(),
            T.RandomIlluminationVoodoo(),      
        ]
    elif image_set == 'val':
        transforms = []
    else:
        ValueError(f'unknown {image_set}')

    return T.Compose(transforms), normalize
