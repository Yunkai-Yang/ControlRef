from contextlib import contextmanager
from typing import List
from itertools import islice

import json, os

import torch

@contextmanager
def preserve_requires_grad(model):
    requires_grad_backup = {name: param.requires_grad for name, param in model.named_parameters()}
    yield

    for name, param in model.named_parameters():
        param.requires_grad = requires_grad_backup[name]


def process_ref_images(image_encoder, ref_list):
    return [
        [image_encoder(ref_image).squeeze(0) for ref_image in ref_images]
        for ref_images in ref_list
    ]


def load_transformer_config(root, subfolder: str = "transformer"):
    with open(os.path.join(root, subfolder, "config.json"), "r", encoding="utf-8") as f:
        model_config = json.load(f)

        model_config.pop("_class_name", None)
        model_config.pop("_diffusers_version", None)
        model_config.pop("_name_or_path", None)

    return model_config