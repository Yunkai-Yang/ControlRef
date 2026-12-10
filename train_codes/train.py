import os, sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import json, math
import argparse
import copy
import logging
import functools
from datetime import timedelta
import torch
import torch.utils.checkpoint
import transformers
import torch.nn.functional as F
from accelerate import Accelerator, InitProcessGroupKwargs
from accelerate.logging import get_logger
from safetensors.torch import load_file
from accelerate.utils import set_seed
from peft import LoraConfig
from packaging import version
from tqdm.auto import tqdm
import diffusers
from diffusers import (
    FlowMatchEulerDiscreteScheduler,
    AutoencoderKLFlux2,
    Flux2Transformer2DModel,
)
from diffusers.optimization import get_scheduler
from diffusers.training_utils import cast_training_params, compute_density_for_timestep_sampling, compute_loss_weighting_for_sd3
from diffusers.utils.import_utils import is_xformers_available
from datetime import datetime

from src.datasets.IMIG import IMIGDataset, collate_fn
from src.utils.flux2.vectorize import load_flux2_text_processer, encode_prompt, process_region_text
from src.models.flux2.model import Flux2VariantTransformer
from src.utils.flux2.warper import image_processor_warper
from src.utils.utils import process_ref_images


logger = get_logger(__name__, log_level="INFO")

def parse_args(input_args=None):
    parser = argparse.ArgumentParser(description="training script.")
    parser.add_argument("--pretrained_model_name_or_path", type=str, default="", required=True)
    parser.add_argument("--work_dir", type=str, default="work_dir",)
    parser.add_argument("--sub_work_dir", type=str, default="")
    parser.add_argument("--latent_norm", type=bool, default=False,)
    parser.add_argument("--max_sequence_length",type=int,default=512,)
    parser.add_argument("--use_8bit_adam", type=bool, default=False,)
    parser.add_argument("--data_root",type=str,default="")
    parser.add_argument("--index_file",type=str,default=None)
    parser.add_argument("--checkpointing_steps",type=int,default=4000,)
    parser.add_argument("--resume_from_checkpoint", type=str, default=None,)
    parser.add_argument("--lora_rank", type=int, default=8, help="The dimension of the LoRA rank.")
    parser.add_argument("--mixed_precision",type=str,default="bf16", choices=["no", "fp16", "bf16"],)
    parser.add_argument("--cache_dir",type=str,default="cache",)
    parser.add_argument("--seed", type=int, default=42, help="A seed for reproducible training.")
    parser.add_argument("--resolution",type=int,default=512,)
    parser.add_argument("--reference_image_width",type=int,default=512,)
    parser.add_argument("--train_batch_size", type=int, default=1)
    parser.add_argument("--guidance_scale",type=float,default=1.0)
    parser.add_argument("--num_train_epochs", type=int, default=None)
    parser.add_argument("--max_train_steps", type=int, default=60000,)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=4)
    parser.add_argument("--learning_rate",type=float,default=1e-5)
    parser.add_argument("--scale_lr",action="store_true",default=False,)
    parser.add_argument("--lr_scheduler",type=str,default="cosine",
                        choices=["linear", "cosine", "cosine_with_restarts", "polynomial","constant", "constant_with_warmup"])
    parser.add_argument("--lr_warmup_steps", type=int, default=500,)
    parser.add_argument("--weighting_scheme",type=str,default="none",
        choices=["sigma_sqrt", "logit_normal", "mode", "cosmap", "none"],
        help=('We default to the "none" weighting scheme for uniform sampling and uniform loss'),
    )
    parser.add_argument("--dataloader_num_workers",type=int,default=0)
    parser.add_argument("--adam_beta1", type=float, default=0.9, help="The beta1 parameter for the Adam optimizer.")
    parser.add_argument("--adam_beta2", type=float, default=0.999, help="The beta2 parameter for the Adam optimizer.")
    parser.add_argument("--adam_weight_decay", type=float, default=1e-2, help="Weight decay to use.")
    parser.add_argument("--adam_epsilon", type=float, default=1e-08, help="Epsilon value for the Adam optimizer")
    parser.add_argument("--max_grad_norm", default=1.0, type=float, help="Max gradient norm.")
    parser.add_argument("--local_rank", type=int, default=-1, help="For distributed training: local_rank")
    parser.add_argument("--enable_xformers_memory_efficient_attention", default=True)

    args = parser.parse_args()
    args.revision = None
    args.variant = None
    if len(args.sub_work_dir) > 0:
        args.work_dir = os.path.join(args.work_dir, args.sub_work_dir)
    args.work_dir = os.path.join(args.work_dir, datetime.now().strftime('%y_%m_%d-%H:%M'))
    env_local_rank = int(os.environ.get("LOCAL_RANK", -1))
    if env_local_rank != -1 and env_local_rank != args.local_rank:
        args.local_rank = env_local_rank
    return args


def main(args, gradient_accumulation_steps):
    # torch.autograd.set_detect_anomaly(True)
    timeout_kwargs = InitProcessGroupKwargs(timeout=timedelta(seconds=3600))
    accelerator = Accelerator(
        gradient_accumulation_steps=gradient_accumulation_steps,
        mixed_precision=args.mixed_precision,
        kwargs_handlers=[timeout_kwargs],
    )

    # Make one log on every process with the configuration for debugging.
    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
        datefmt="%m/%d/%Y %H:%M:%S",
        level=logging.INFO,
    )
    logger.info(accelerator.state, main_process_only=False)
    if accelerator.is_local_main_process:
        transformers.utils.logging.set_verbosity_warning()
        diffusers.utils.logging.set_verbosity_info()
    else:
        transformers.utils.logging.set_verbosity_error()
        diffusers.utils.logging.set_verbosity_error()

    # If passed along, set the training seed now.
    if args.seed is not None:
        set_seed(args.seed)

    # For mixed precision training we cast all non-trainable weights (vae, non-lora text_encoder and non-lora unet) to half-precision
    # as these weights are only used for inference, keeping weights in full precision is not required.
    weight_dtype = torch.float32
    if accelerator.mixed_precision == "fp16":
        weight_dtype = torch.float16
    elif accelerator.mixed_precision == "bf16":
        weight_dtype = torch.bfloat16
    _device = accelerator.device

    # Load scheduler and models
    noise_scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(
        args.pretrained_model_name_or_path, subfolder="scheduler"
    )
    noise_scheduler_copy = copy.deepcopy(noise_scheduler)

    vae = AutoencoderKLFlux2.from_pretrained(
        args.pretrained_model_name_or_path,
        subfolder="vae",
    ).to(_device, dtype=weight_dtype)
    vae_scale_factor = 2 ** (len(vae.config.block_out_channels) - 1)
    vae.requires_grad_(False)
    vae.eval()

    image_encoder, _ = image_processor_warper(vae, weight_dtype, _device)

    text_tokenizer, text_encoder = load_flux2_text_processer(
        args.pretrained_model_name_or_path, _device, weight_dtype
    )

    transformer = Flux2Transformer2DModel.from_pretrained(
        args.pretrained_model_name_or_path,
        subfolder="transformer",
        device_map=None,
        low_cpu_mem_usage=False,
    ).to(_device, dtype=weight_dtype)
    transformer.requires_grad_(False)
    
    ref_lora_modules = Flux2VariantTransformer._get_ref_branch_lora_modules(transformer)
    layout_lora_modules = Flux2VariantTransformer._get_layout_branch_lora_modules(transformer)
    backbone_lora_modules = Flux2VariantTransformer._get_single_stream_lora_modules(transformer)
    lora_rank = args.lora_rank

    layout_lora_config = LoraConfig(
        r=lora_rank,
        lora_alpha=256 if lora_rank > 256 else 2 * lora_rank,
        init_lora_weights="gaussian",
        target_modules=layout_lora_modules,
    )
    transformer.add_adapter(layout_lora_config, adapter_name='layout')

    ref_lora_config = LoraConfig(
        r=lora_rank,
        lora_alpha=256 if lora_rank > 256 else 2 * lora_rank,
        init_lora_weights="gaussian",
        target_modules=ref_lora_modules,
    )
    transformer.add_adapter(ref_lora_config, adapter_name='ref')

    backbone_lora_config = LoraConfig(
        r=lora_rank,
        lora_alpha=256 if lora_rank > 256 else 2 * lora_rank,
        init_lora_weights="gaussian",
        target_modules=backbone_lora_modules,
    )
    transformer.add_adapter(backbone_lora_config, adapter_name='default')

    transformer.set_adapters(["layout", "default", "ref"])

    for name, param in transformer.named_parameters():
        param.requires_grad_("lora_" in name)

    transformer = Flux2VariantTransformer(
        transformer, use_cond=True
    ).to(_device, dtype=weight_dtype)
    transformer.layout_embbedder.requires_grad_(True)
    
    # Preprocessing the datasets.
    train_dataset = IMIGDataset(
        dataset_root=args.data_root,
        index_file=args.index_file,
        text_drop_prob=0.0,
        target_image_width=args.resolution,
        reference_image_width=args.reference_image_width,
        data_mix_ratio={"composite": 1, "base": 1},
        vae_scale_factor=vae_scale_factor,
        shuffle=True,
    )
    train_dataloader = torch.utils.data.DataLoader(
        train_dataset,
        shuffle=True,
        collate_fn=collate_fn,
        batch_size=args.train_batch_size,
        num_workers=args.dataloader_num_workers,
    )
    logger.info("Training dataset and Dataloader initialized successfully.")

    if args.enable_xformers_memory_efficient_attention:
        if is_xformers_available():
            import xformers

            xformers_version = version.parse(xformers.__version__)
            if xformers_version == version.parse("0.0.16"):
                logger.warning(
                    "xFormers 0.0.16 cannot be used for training in some GPUs. If you observe problems during training, please update xFormers to at least 0.0.17. See https://huggingface.co/docs/diffusers/main/en/optimization/xformers for more details."
                )
            transformer.enable_xformers_memory_efficient_attention()
        else:
            raise ValueError("xformers is not available. Make sure it is installed correctly")
        
    if args.scale_lr:
        args.learning_rate = args.learning_rate * args.gradient_accumulation_steps * args.train_batch_size * accelerator.num_processes

    # Make sure the trainable params are in float32.
    if args.mixed_precision == "fp16":
        # only upcast trainable parameters (LoRA) into fp32
        cast_training_params(transformer, dtype=torch.float32)

    if args.use_8bit_adam:
        import bitsandbytes as bnb
        optimizer_cls = bnb.optim.AdamW8bit
    else:
        optimizer_cls = torch.optim.AdamW

    num_lora_trainable_param = 0
    num_full_trainable_param = 0
    lora_ft_params = []
    full_ft_params = []

    for k, p in transformer.named_parameters():
        if p.requires_grad:
            if 'lora_' in k:
                lora_ft_params.append(p)
                num_lora_trainable_param += p.numel()
            else:
                full_ft_params.append(p)
                num_full_trainable_param += p.numel()
    
    num_lora_trainable_param = num_lora_trainable_param / 1024 / 1024
    num_full_trainable_param = num_full_trainable_param / 1024 / 1024
    logger.info(f"Number of lora trainable param: {num_lora_trainable_param:.4f}M")
    logger.info(f"Number of full trainable param: {num_full_trainable_param:.4f}M")

    optimizer = optimizer_cls(
        [
            {"params": lora_ft_params, 'lr': args.learning_rate},
            {"params": full_ft_params, 'lr': args.learning_rate},
        ],
        betas=(args.adam_beta1, args.adam_beta2),
        weight_decay=args.adam_weight_decay,
        eps=args.adam_epsilon,
    )
    logger.info("Optimizer initialized successfully.")

    # Scheduler and math around the number of training steps.
    # Check the PR https://github.com/huggingface/diffusers/pull/8312 for detailed explanation.
    num_warmup_steps_for_scheduler = args.lr_warmup_steps * accelerator.num_processes
    if args.max_train_steps is None:
        len_train_dataloader_after_sharding = math.ceil(len(train_dataloader) / accelerator.num_processes)
        num_update_steps_per_epoch = math.ceil(len_train_dataloader_after_sharding / args.gradient_accumulation_steps)
        num_training_steps_for_scheduler = (
            args.num_train_epochs * num_update_steps_per_epoch * accelerator.num_processes
        )
    else:
        num_training_steps_for_scheduler = args.max_train_steps * accelerator.num_processes

    lr_scheduler = get_scheduler(
        args.lr_scheduler,
        optimizer=optimizer,
        num_warmup_steps=num_warmup_steps_for_scheduler,
        num_training_steps=num_training_steps_for_scheduler,
    )
    logger.info(f"lr_scheduler:{args.lr_scheduler} initialized successfully.")

    # Handle the repository creation
    if accelerator.is_main_process:
        os.makedirs(args.work_dir, exist_ok=True)
        logger.info(f"Ckpt will be saved in {args.work_dir}!")

    # Prepare everything with our `accelerator`.
    transformer, optimizer, train_dataloader, lr_scheduler = accelerator.prepare(
        transformer,
        optimizer,
        train_dataloader,
        lr_scheduler
    )

    # We need to recalculate our total training steps as the size of the training dataloader may have changed.
    num_update_steps_per_epoch = math.ceil(len(train_dataloader) / args.gradient_accumulation_steps)
    if args.max_train_steps is None:
        args.max_train_steps = args.num_train_epochs * num_update_steps_per_epoch
        if num_training_steps_for_scheduler != args.max_train_steps * accelerator.num_processes:
            logger.warning(
                f"The length of the 'train_dataloader' after 'accelerator.prepare' ({len(train_dataloader)}) does not match "
                f"the expected length ({len_train_dataloader_after_sharding}) when the learning rate scheduler was created. "
                f"This inconsistency may result in the learning rate scheduler not functioning properly."
            )
    # Afterwards we recalculate our number of training epochs
    args.num_train_epochs = math.ceil(args.max_train_steps / num_update_steps_per_epoch)

    # We need to initialize the trackers we use, and also store our configuration.
    # The trackers initializes automatically on the main process.
    if accelerator.is_main_process:
        accelerator.init_trackers("ControlRef", config=vars(args))

    # Train!
    total_batch_size = args.train_batch_size * accelerator.num_processes * accelerator.gradient_accumulation_steps

    logger.info("***** Running ControlRef Training *****")
    logger.info(f"  Num examples = {len(train_dataset)}")
    logger.info(f"  Num Epochs = {args.num_train_epochs}")
    logger.info(f"  Instantaneous batch size per device = {args.train_batch_size}")
    logger.info(f"  Total train batch size (w. parallel, distributed & accumulation) = {total_batch_size}")
    logger.info(f"  Gradient Accumulation steps = {accelerator.gradient_accumulation_steps}")
    logger.info(f"  Total optimization steps = {args.max_train_steps}")
    global_step = 0
    first_epoch = 0

    if args.resume_from_checkpoint:
        accelerator.print(f"Resuming from checkpoint {args.resume_from_checkpoint}")
        accelerator.load_state(args.resume_from_checkpoint)
        global_step = int(args.resume_from_checkpoint.split("-")[-1])
        initial_global_step = global_step
        first_epoch = global_step // num_update_steps_per_epoch
    else:
        initial_global_step = 0
    
    progress_bar = tqdm(
        range(0, args.max_train_steps),
        initial=initial_global_step,
        desc="Steps",
        # Only show the progress bar once on each machine.
        disable=not accelerator.is_local_main_process,
    )

    def get_sigmas(timesteps, n_dim=4, dtype=torch.float32):
        sigmas = noise_scheduler_copy.sigmas.to(device=_device, dtype=dtype)
        schedule_timesteps = noise_scheduler_copy.timesteps.to(_device)
        timesteps = timesteps.to(_device)
        step_indices = [(schedule_timesteps == t).nonzero().item() for t in timesteps]

        sigma = sigmas[step_indices].flatten()
        while len(sigma.shape) < n_dim:
            sigma = sigma.unsqueeze(-1)
        return sigma

    max_sequence_length = args.max_sequence_length
    for epoch in range(first_epoch, args.num_train_epochs):
        transformer.train()
        
        for step, batch in enumerate(train_dataloader):
            with torch.no_grad():
                prompt_embeds = encode_prompt(
                    prompt=batch["prompts"],
                    tokenizer=text_tokenizer,
                    text_encoder=text_encoder,
                    max_sequence_length=max_sequence_length,
                )
                latent_image = image_encoder(batch["target"])

                # Condtional signal preparation
                cond_dict = {
                    "region_txt": process_region_text(
                        text_encoder=text_encoder,
                        tokenizer=text_tokenizer,
                        batch_region_text=batch["region_text"],
                        max_sequence_length=32,),
                    "bbox": [
                        bbox.to(_device, dtype=weight_dtype) for bbox in batch['bbox']
                    ],
                    "seq_tokens": [
                        [m_lens, len(p)] for m_lens, p in zip(batch["main_tokens"], prompt_embeds)
                    ],
                    "ref": process_ref_images(image_encoder, batch["ref"]),
                    "ref_pos_id": [
                        [p_id.to(_device) for p_id in ref_pos_ids]
                        for ref_pos_ids in batch["ref_pos_id"]
                    ],
                    **batch["ref_info"],
                }
                noise = torch.randn_like(latent_image)
                bsz = latent_image.shape[0]

                u = compute_density_for_timestep_sampling(
                    weighting_scheme=args.weighting_scheme,
                    batch_size=bsz,
                )
                indices = (u * noise_scheduler_copy.config.num_train_timesteps).long()
                timesteps = noise_scheduler_copy.timesteps[indices].to(_device)

                # zt = (1 - texp) * x + texp * z1
                sigmas = get_sigmas(timesteps, n_dim=latent_image.ndim, dtype=latent_image.dtype)
                noisy_model_input = (1.0 - sigmas) * latent_image + sigmas * noise

            with accelerator.accumulate(transformer):
            # Predict the noise residual
                model_pred = transformer(
                    hidden_states=noisy_model_input,
                    timestep=timesteps / 1000,
                    encoder_hidden_states=prompt_embeds,
                    return_dict=False,
                    guidance=None,
                    cond_dict=cond_dict,
                )[0]

                weighting = compute_loss_weighting_for_sd3(weighting_scheme=args.weighting_scheme, sigmas=sigmas)
                target = noise - latent_image

                loss = torch.mean(
                    (weighting.float() * (model_pred.float() - target.float()) ** 2).reshape(target.shape[0], -1),
                    1,
                )
                loss = loss.mean()

                accelerator.backward(loss)

                if accelerator.sync_gradients:
                    params_to_clip = transformer.parameters()
                    accelerator.clip_grad_norm_(params_to_clip, args.max_grad_norm)
                
                optimizer.step()
                lr_scheduler.step()
                optimizer.zero_grad()

            # Checks if the accelerator has performed an optimization step behind the scenes
            if accelerator.sync_gradients:
                progress_bar.update(1)
                global_step += 1
                if global_step % args.checkpointing_steps == 0:
                    save_path = os.path.join(args.work_dir, f"checkpoint-{global_step}")
                    accelerator.save_state(save_path)
                    if accelerator.is_main_process:
                        logger.info(f"Saved state to {save_path}")
            
            if accelerator.is_main_process:
                free_memory, total_memory = torch.cuda.mem_get_info()
                used_mem = total_memory - free_memory
                used_mem = round(used_mem / 1024 ** 3, 2)
                logs = {
                    "loss": loss.detach().item(),
                    "lr": lr_scheduler.get_last_lr()[0],
                    "vRAM": used_mem,
                }
                progress_bar.set_postfix(**logs)
                accelerator.log(logs, step=global_step)

            if global_step >= args.max_train_steps:
                break

        accelerator.wait_for_everyone()

    accelerator.end_training()


if __name__ == "__main__":
    args = parse_args()
    main(args, gradient_accumulation_steps=args.gradient_accumulation_steps)