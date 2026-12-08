#!/bin/bash

accelerate launch --config_file accelerate_configs/zero2.yaml \
    --num_processes=8 \
    train_codes/train.py \
        --pretrained_model_name_or_path flux2_klein_9b \
        --work_dir flux2_9b_sft \
        --data_root imig_100k \
        --seed 42 \
        --train_batch_size 2 \
        --dataloader_num_workers 1 \
        --max_train_steps 30000 \
        --lora_rank 256 \
        --resolution 512 \
        --use_8bit_adam 1 \
        --checkpointing_steps 5000 \
        --learning_rate 1e-5 \
        --gradient_accumulation_steps 4