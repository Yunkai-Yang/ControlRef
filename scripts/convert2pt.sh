#!/bin/bash


model_path="Model checkpoint path trained by zero2/3"

python convert_tensor.py ${model_path} ${model_path} --safe_serialization --precision 16