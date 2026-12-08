import json
import math
import os
import random
import threading
from concurrent.futures import ThreadPoolExecutor
from typing import Optional

import torch
from PIL import Image
from torch.utils.data import Dataset
from diffusers.image_processor import VaeImageProcessor

from src.utils.text_template import get_edit_chat_template
from src.utils.dpo.topology import determine_mask_sequence, stack_images_with_masks
from .mixin_v2 import RefPositionMixin


def closest_upper_16x(n):
    return ((int(n) + 15) // 16) * 16

def partial_shuffle(arr, k):
    n = len(arr)
    k = min(k, n)
    
    for i in range(k):
        j = random.randrange(i, n)
        arr[i], arr[j] = arr[j], arr[i]
    
    return arr[:k]

class IMIGDataset(Dataset, RefPositionMixin):
    def __init__(
        self,
        dataset_root: str,
        text_drop_prob: float = 0.0,
        ref_drop_prob: float = 0.0,
        using_enhance_rate: float = 0.5,
        reference_image_width: float = 512,
        target_image_width: float = 1024,
        using_aligned_face_ratio: float = 0.75,
        data_mix_ratio: dict | None = None,
        vae_scale_factor: int = 8,
        patch_size: int = 2,
        shuffle: bool = False,
        index_file: Optional[str] = None,
    ):
        self.dataset_root = dataset_root
        self.text_drop_prob = text_drop_prob
        self.ref_drop_prob = ref_drop_prob
        self.pS = vae_scale_factor * patch_size
        self.vae_scale_factor = vae_scale_factor
        self.image_processor = VaeImageProcessor(vae_scale_factor=self.vae_scale_factor * 2, do_resize=False, do_convert_rgb=True)
        self.mask_processor = VaeImageProcessor(
            vae_scale_factor=self.vae_scale_factor * 2, do_resize=False, do_convert_grayscale=True, do_normalize=False
        )

        self.using_enhance_rate = using_enhance_rate
        self.reference_image_area = reference_image_width * reference_image_width
        self.ref_width = reference_image_width
        self.main_width = target_image_width
        self.using_aligned_face_ratio = using_aligned_face_ratio

        self.data = []
        self.sub_dataset_dirs = {}

        def get_base_dataset():
            sub_datasets = ["imig-basic", "imig-complex"]
            subdataset_data = []
            for sub_dataset in sub_datasets:
                sub_dataset_root = os.path.join(self.dataset_root, sub_dataset)
                with open(os.path.join(sub_dataset_root, "filtered_prompts.json")) as f:
                    sub_data = json.load(f)
                for data in sub_data:
                    data["sub_dataset"] = sub_dataset
                subdataset_data.extend(sub_data)
                self.sub_dataset_dirs[sub_dataset] = {
                    "image_root": os.path.join(sub_dataset_root, "data"),
                    "instance_image_root": os.path.join(sub_dataset_root, "instance_data"),
                    "masked_instance_root": os.path.join(sub_dataset_root, "masked_instance_data"),
                    "repainted_image_root": os.path.join(sub_dataset_root, "kontext_data"),
                    "masked_repainted_root": os.path.join(sub_dataset_root, "masked_kontext_data"),
                }
            return subdataset_data

        def get_composite_dataset():
            sub_datasets = ["imig-composite", "imig-multicomposite"]
            subdataset_data = []
            for sub_dataset in sub_datasets:
                sub_dataset_root = os.path.join(self.dataset_root, sub_dataset)
                with open(os.path.join(sub_dataset_root, "filtered_prompts.json")) as f:
                    sub_data = json.load(f)
                for data in sub_data:
                    data["sub_dataset"] = sub_dataset
                subdataset_data.extend(sub_data)
                self.sub_dataset_dirs[sub_dataset] = {
                    "image_root": os.path.join(sub_dataset_root, "composite_images"),
                    "reference_image_root": os.path.join(sub_dataset_root, "reference_masks"),
                    "reference_mask_root": os.path.join(sub_dataset_root, "reference_masks"),
                    "aligned_face_root": os.path.join(sub_dataset_root, "aligned_faces"),
                }
            return subdataset_data

        base_data = get_base_dataset()
        composite_data = get_composite_dataset()

        if index_file is None:
            if data_mix_ratio is None:
                self.data = base_data + composite_data
            else:
                base_ratio = min(data_mix_ratio.get("base", 0.5), 1)
                base_data_len = int(len(base_data) * base_ratio)

                composite_ratio = min(data_mix_ratio.get("composite", 0.5), 1)
                composite_data_len = int(len(composite_data) * composite_ratio)
                
                if shuffle:
                    self.data = partial_shuffle(base_data, base_data_len) + partial_shuffle(composite_data, composite_data_len)
                else:
                    self.data = base_data[:base_data_len] + composite_data[:composite_data_len]
        else:
            with open(index_file, "r", encoding="utf-8") as f:
                self.data = json.load(f)

    def __len__(self):
        return len(self.data)
    
    def round_to_upper_16x(self, height, width):
        return closest_upper_16x(height), closest_upper_16x(width)
    
    def _process_bbox(self, x1y1_x2y2, main_size, scale_vec):
        bbox = (torch.as_tensor(x1y1_x2y2, dtype=torch.float32) * scale_vec).floor().int()
        main_height, main_width = main_size
        W_token = main_width // self.pS
        
        x1, y1, x2, y2 = bbox.tolist()

        if x1 > x2:
            x1, x2 = x2, x1
        if y1 > y2:
            y1, y2 = y2, y1

        s_col, s_row = x1 // self.pS, y1 // self.pS
        e_col, e_row = math.ceil(x2 / self.pS), math.ceil(y2 / self.pS)

        s_col, e_col = min(s_col, e_col), max(s_col, e_col)
        s_row, e_row = min(s_row, e_row), max(s_row, e_row)

        indices = [
            r * W_token + c
            for r in range(s_row, e_row)
            for c in range(s_col, e_col)
        ]

        h_tokens = e_row - s_row
        w_tokens = e_col - s_col

        norm = torch.tensor([main_width, main_height, main_width, main_height], dtype=torch.float32)
        bbox_norm = torch.tensor([x1, y1, x2, y2], dtype=torch.float32) / norm
        
        return (
            bbox_norm,
            indices,
            [
                (s_row, h_tokens, s_col, w_tokens),
                (int(y1 - s_row * self.pS), int(y2 - y1), int(x1 - s_col * self.pS), int(x2 - x1)),
            ],
        )

    def _place_ref_image(self, ref_image, ref_mask, yx_tuple):
        H = W = self.main_width
        h, w = ref_image.shape[-2:]
        y_start, x_start = yx_tuple

        full_image = torch.zeros((3, H, W), dtype=torch.float32)
        full_mask = torch.zeros((1, H, W), dtype=torch.bool)

        full_image[:, y_start: y_start + h, x_start: x_start + w] = ref_image
        full_mask[:, y_start: y_start + h, x_start: x_start + w] = ref_mask
        
        return full_image, full_mask
    
    def _align_ref_image(self, ref_image, ref_mask, layout_span):
        mask_image = ref_mask

        (
            (y_start, y_span, x_start, x_span),
            (y_inner_st, inner_h, x_inner_st, inner_w)
        ) = layout_span
        new_size = (inner_w, inner_h)

        ref_image = ref_image.resize(new_size, Image.LANCZOS)
        mask_image = mask_image.resize(new_size, Image.NEAREST)
        canvas = torch.ones(
            (1, 3, y_span * self.pS, x_span * self.pS), dtype=torch.float32,
        )

        tokens = y_span * x_span
        instance_image = self.image_processor.preprocess(ref_image)
        instance_mask = self.mask_processor.preprocess(mask_image).bool()
        instance_image[~instance_mask.expand(-1, 3, -1, -1)] = 1
        
        canvas[
            :, :, y_inner_st: y_inner_st + inner_h, x_inner_st: x_inner_st + inner_w
        ] = instance_image
        
        return (
            canvas,
            tokens,
            self.process_ref_pos_id((y_start, x_start), (y_span, x_span)),
            self._place_ref_image(
                instance_image,
                instance_mask,
                (
                    y_start * self.pS + y_inner_st,
                    x_start * self.pS + x_inner_st
                ))
        )

    def _preprocess_base_ref(self, wrap_param):
        ref, item, scale_vec, main_size, enable_skip = wrap_param
        bbox, indices, layout_span = self._process_bbox(ref["bbox"], main_size, scale_vec)

        enhanced = False
        if torch.rand(1) < self.using_enhance_rate:
            ref_image_path = os.path.join(
            self.sub_dataset_dirs[item["sub_dataset"]]["repainted_image_root"],
                f"{item['index']:06d}_{ref['index']}.jpg",
            )
            mask_image_path = os.path.join(
                self.sub_dataset_dirs[item["sub_dataset"]]["masked_repainted_root"],
                f"{item['index']:06d}_{ref['index']}_mask.png",
            )
            enhanced = True
        else:
            ref_image_path = os.path.join(
                self.sub_dataset_dirs[item["sub_dataset"]]["instance_image_root"],
                f"{item['index']:06d}_{ref['index']}.jpg",
            )
            mask_image_path = os.path.join(
                self.sub_dataset_dirs[item["sub_dataset"]]["masked_instance_root"],
                f"{item['index']:06d}_{ref['index']}_mask.png",
            )

        ref_image = Image.open(ref_image_path).convert("RGB")
        mask_image = Image.open(mask_image_path).convert("L")
        if enable_skip and torch.rand(1) < self.ref_drop_prob:
            instance_image, ref_lens, ref_pos_id = None, 0, None
        else:
            try:
                instance_image, ref_lens, ref_pos_id, full_ref = self._align_ref_image(ref_image, mask_image, layout_span)
            except:
                instance_image, ref_lens, ref_pos_id = None, None, None
                bbox = None
                full_ref = None
        
        return  {
            "image": instance_image,
            "bbox": bbox,
            "phrase": ref["phrase"],
            "enhanced": enhanced,
            "contain_face": False,
            "indices": indices,
            "ref_lens": ref_lens,
            "ref_pos_id": ref_pos_id,
            "full_ref_info": full_ref,
        }
    
    def _process_complex_ref(self, wrap_param):
        i, phrase, item, scale_vec, main_size, enable_skip = wrap_param
        main_height, main_width = main_size
        indices_mapping = item["indices"]
        contain_face = False

        if (
            item["face_bbox"][i] is not None
            and item["face_bbox"][i]["aligned_face_bbox"] is not None
            and (item["bbox"][i] is None or torch.rand(1) < self.using_aligned_face_ratio)
        ):
            contain_face = True
            target_face_bbox = torch.tensor(item["face_bbox"][i]["target"], dtype=torch.float32)
            target_face_bbox_center = (
                (target_face_bbox[1] + target_face_bbox[3]) / 2, # y 
                (target_face_bbox[0] + target_face_bbox[2]) / 2, # x
            )
            aligned_face_bbox = torch.tensor(item["face_bbox"][i]["aligned_face_bbox"], dtype=torch.float32)

            aligned_face_bbox_width = aligned_face_bbox[2] - aligned_face_bbox[0]
            aligned_face_bbox_height = aligned_face_bbox[3] - aligned_face_bbox[1]
            aligned_face_bbox_area = aligned_face_bbox_width * aligned_face_bbox_height

            target_face_bbox_width = target_face_bbox[2] - target_face_bbox[0]
            target_face_bbox_height = target_face_bbox[3] - target_face_bbox[1]

            aligned_face_path = os.path.join(
                self.sub_dataset_dirs[item["sub_dataset"]]["aligned_face_root"],
                f"{item['index']:06d}_{indices_mapping[i]}_aligned_face.png",
            )
            aligned_face = Image.open(aligned_face_path).convert("RGBA")
            aligned_face_mask = aligned_face.split()[-1].convert("L")

            aligned_face_image_area = aligned_face.width * aligned_face.height
            face_scale_factor = (aligned_face_image_area / aligned_face_bbox_area) ** 0.5

            # scale the target bbox around its center
            target_face_bbox_center_x, target_face_bbox_center_y = target_face_bbox_center
            target_face_bbox_width_scaled = target_face_bbox_width * face_scale_factor
            target_face_bbox_height_scaled = target_face_bbox_height * face_scale_factor
            new_target_face_bbox = torch.tensor(
                [
                    torch.clamp(target_face_bbox_center_y - target_face_bbox_width_scaled / 2, min=0).item(),
                    torch.clamp(target_face_bbox_center_x - target_face_bbox_height_scaled / 2, min=0).item(),
                    torch.clamp(
                        target_face_bbox_center_y + target_face_bbox_width_scaled / 2,
                        max=main_width,
                    ).item(),
                    torch.clamp(
                        target_face_bbox_center_x + target_face_bbox_height_scaled / 2,
                        max=main_height,
                    ).item(),
                ],
                dtype=torch.int32,
            )
            bbox, indices, layout_span = self._process_bbox(new_target_face_bbox, main_size, scale_vec)
            ref_image = aligned_face.convert("RGB")
            mask_image = aligned_face_mask
        else:
            bbox, indices, layout_span = self._process_bbox(item["bbox"][i]["bbox"], main_size, scale_vec)
            ref_image_path = os.path.join(
                self.sub_dataset_dirs[item["sub_dataset"]]["reference_image_root"],
                f"{item['index']:06d}_{indices_mapping[i]}.jpg",
            )
            mask_image_path = os.path.join(
                self.sub_dataset_dirs[item["sub_dataset"]]["reference_mask_root"],
                f"{item['index']:06d}_{indices_mapping[i]}_mask.png",
            )
            ref_image = Image.open(ref_image_path).convert("RGB")
            mask_image = Image.open(mask_image_path).convert("L")
            if item["face_bbox"][i] is not None:
                contain_face = True

        if enable_skip and torch.rand(1) < self.ref_drop_prob:
            instance_image, ref_lens, ref_pos_id = None, 0, None
            full_ref = None
        else:
            try:
                instance_image, ref_lens, ref_pos_id, full_ref = self._align_ref_image(ref_image, mask_image, layout_span)
            except:
                instance_image, ref_lens, ref_pos_id = None, None, None
                bbox = None
                full_ref = None

        return {
            "image": instance_image,
            "bbox": bbox,
            "phrase": phrase,
            "contain_face": contain_face,
            "indices": indices,
            "ref_lens": ref_lens,
            "ref_pos_id": ref_pos_id,
            "full_ref_info": full_ref,
        }
    
    def _resize_target_image(self, target_path):
        main_image_orig = Image.open(target_path).convert("RGB")
        main_image = main_image_orig

        new_w, new_h = self.main_width, self.main_width
        tokens = new_h * new_w // (self.pS ** 2)
        main_image = main_image_orig.resize((new_w, new_h))

        h_scale_factor = new_h / main_image_orig.height
        w_scale_factor = new_w / main_image_orig.width
        scale_vec = torch.tensor([w_scale_factor, h_scale_factor, w_scale_factor, h_scale_factor], dtype=torch.float32)
        
        return main_image, scale_vec, tokens

    def __getitem__(self, idx):
        max_workers = 8
        item = self.data[idx]
        if "instance" in item:
            reference_images = item["instance"]
        else:
            reference_images = item["reference_images"]

        image_path = os.path.join(
            self.sub_dataset_dirs[item["sub_dataset"]]["image_root"],
            f"{item['index']:06d}.jpg",
        )

        main_image, scale_vec, main_tokens = self._resize_target_image(image_path)
        new_h = main_image.height
        new_w = main_image.width

        if item["sub_dataset"] in ["imig-basic", "imig-complex"]:
            if torch.rand(1) < self.text_drop_prob:
                caption = ""
            else:
                caption = item["prompt"]
                       
            with ThreadPoolExecutor(max_workers=max_workers) as executor:
                reference_data = list(executor.map(
                    lambda p: self._preprocess_base_ref(p),
                    [(ref_info, item, scale_vec, (new_h, new_w), j!=0) for j, ref_info in enumerate(reference_images)]
                ))
                
        elif item["sub_dataset"] in ["imig-composite", "imig-multicomposite"]:
            caption = item["prompt"]

            with ThreadPoolExecutor(max_workers=max_workers) as executor:
                reference_data = list(executor.map(
                    lambda p: self._process_complex_ref(p),
                    [(ref_id, phrase, item, scale_vec, (new_h, new_w), ref_id!=0)
                    for ref_id, phrase in enumerate(reference_images)
                ]))

        free_indices = set(range((new_h // self.pS) * (new_w // self.pS)))
        sum_ref_len = 0
        ref_indices = []
        ref_list = []
        region_text_list = []
        bbox = []
        drop_index = []
        ref_pos_id = []
        full_ref_mask_list = []
        full_ref_image_list = []

        ith = 0
        for ref_item in reference_data:
            if ref_item["bbox"] is None:
                continue

            indices = ref_item["indices"]
            free_indices = free_indices - set(indices)

            sum_ref_len += ref_item["ref_lens"]
            if ref_item["image"] is None:
                drop_index.append(ith)
            else:
                ref_list.append(ref_item["image"])
                ref_pos_id.append(ref_item["ref_pos_id"])
                
                ref_image, ref_mask = ref_item["full_ref_info"]
                full_ref_mask_list.append(ref_mask)
                full_ref_image_list.append(ref_image)
            
            region_text_list.append(ref_item["phrase"])
            bbox.append(ref_item["bbox"])
            ref_indices.append(indices)
            ith += 1

        ref_orders = determine_mask_sequence(full_ref_mask_list)
        layout_image = stack_images_with_masks(
            [full_ref_image_list[ith] for ith in ref_orders],
            [full_ref_mask_list[ith] for ith in ref_orders],
        )

        return {
            "target": self.image_processor.preprocess(main_image),
            "prompts": get_edit_chat_template(caption),
            "free_indices": list(free_indices),
            "region_text": region_text_list,
            "bbox": torch.stack(bbox, dim=0),
            "indices": ref_indices,
            "image_path": image_path,
            "ref_list": ref_list,
            "main_tokens": main_tokens,
            "ref_tokens": sum_ref_len,
            "drop_index": drop_index,
            "ref_pos_id": ref_pos_id,
            "less_preferred": layout_image,
        }


def collate_fn(examples):
    return {
        "target": torch.cat([elem["target"] for elem in examples], dim=0),
        "prompts": [elem["prompts"] for elem in examples],
        "bbox": [elem["bbox"] for elem in examples],
        "region_text": [elem["region_text"] for elem in examples],
        "image_path": [elem["image_path"] for elem in examples],
        "ref_info":{
            "free_indices": [elem["free_indices"] for elem in examples],
            "indices": [elem["indices"] for elem in examples],
            "ref_tokens": [elem["ref_tokens"] for elem in examples],
            "drop_index": [elem["drop_index"] for elem in examples],
        },
        "ref": [elem["ref_list"] for elem in examples],
        "main_tokens": [elem["main_tokens"] for elem in examples],
        "ref_pos_id": [elem["ref_pos_id"] for elem in examples],
        "less_preferred": torch.cat([elem["less_preferred"] for elem in examples], dim=0),
    }