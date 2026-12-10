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

from src.datasets.IMIG_dpo import IMIGDataset, collate_fn
from src.utils.flux2.vectorize import load_flux2_text_processer, encode_prompt, process_region_text
from src.models.flux2.model import Flux2VariantTransformer
from src.utils.flux2.warper import image_processor_warper
from src.utils.utils import process_ref_images, load_transformer_config
from src.utils.lora import lora_modules_injection
from src.utils.dpo.copy import tensor_copy

# os.environ['NCCL_P2P_DISABLE'] = '1'
# os.environ['NCCL_IB_DISABLE'] = '1'
logger = get_logger(__name__, log_level="INFO")


def parse_args(input_args=None):
    parser = argparse.ArgumentParser(description="training script.")
    parser.add_argument("--pretrained_model_name_or_path", type=str, required=True)
    parser.add_argument("--sft_transformer_ckpt", type=str, required=True)
    parser.add_argument("--work_dir", type=str, default="work_dir",)
    parser.add_argument("--sub_work_dir", type=str, default="")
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
    parser.add_argument("--dpo_beta",type=int,default=1000,)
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

    transformer = Flux2Transformer2DModel(
        **load_transformer_config(args.pretrained_model_name_or_path)
    ).to(_device, dtype=weight_dtype)
    
    transformer = lora_modules_injection(
        transformer,
        lora_names=[
            "layout_ref", "ref_ref", "default_ref"
        ],
        target_modules=[
            Flux2VariantTransformer._get_layout_branch_lora_modules(transformer),
            Flux2VariantTransformer._get_ref_branch_lora_modules(transformer),
            Flux2VariantTransformer._get_single_stream_lora_modules(transformer)
        ],
        lora_rank=args.lora_rank,
    )
    transformer.requires_grad_(False) # Freeze Reference Model Weights

    transformer = lora_modules_injection(
        transformer,
        lora_names=[
            "layout", "ref", "default"
        ],
        target_modules=[
            Flux2VariantTransformer._get_layout_branch_lora_modules(transformer),
            Flux2VariantTransformer._get_ref_branch_lora_modules(transformer),
            Flux2VariantTransformer._get_single_stream_lora_modules(transformer)
        ],
        lora_rank=args.lora_rank,
    )

    transformer.set_adapters(
        ["layout", "default", "ref", "layout_ref", "default_ref", "ref_ref"]
    )
    
    trainable_adapters = {"layout", "default", "ref"}
    for name, param in transformer.named_parameters():
        param.requires_grad_(
            "lora_" in name
            and any(a in name.split(".") for a in trainable_adapters)
        )

    transformer = Flux2VariantTransformer(
        transformer, use_cond=True
    ).to(_device, dtype=weight_dtype)
    transformer.layout_embbedder.requires_grad_(False)

    if args.resume_from_checkpoint is None:
        model_state_dict = {}
        safetensors_files = [
            f for f in os.listdir(args.sft_transformer_ckpt)
            if f.endswith(".safetensors")
        ]
        for tensor_file in safetensors_files:
            model_ckpt = os.path.join(args.sft_transformer_ckpt, tensor_file)
            tmp = load_file(model_ckpt)
            model_state_dict.update(tmp)
        
        ref_model_state_dict = {}
        for k, v in model_state_dict.items():
            if "lora_" in k:
                if ".ref." in k:
                    old_name = ".ref."
                    new_name = ".ref_ref."
                elif ".layout." in k:
                    old_name = ".layout."
                    new_name = ".layout_ref."
                else:
                    old_name = ".default."
                    new_name = ".default_ref."
                ref_model_state_dict[k.replace(old_name, new_name)] = v.clone()
        
        model_state_dict.update(ref_model_state_dict)
        transformer.load_state_dict(
            model_state_dict, strict=True
        )
        logger.info(f"Load sft model checkpoint from {args.sft_transformer_ckpt} successfully.")
        del model_state_dict, ref_model_state_dict
    
    # Preprocessing the datasets.
    train_dataset = IMIGDataset(
        dataset_root=args.data_root,
        index_file=args.index_file,
        text_drop_prob=0.0,
        target_image_width=args.resolution,
        reference_image_width=args.reference_image_width,
        data_mix_ratio={"composite": 1, "base": 1},
        vae_scale_factor=vae_scale_factor,
        shuffle=False,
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
                less_preferred = image_encoder(batch["less_preferred"])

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
                noisy_less_preferred = (1.0 - sigmas) * less_preferred + sigmas * noise

                (
                    hidden_states,
                    encoder_hidden_states,
                    RoPE_embeds,
                    cond_dict
                ) = transformer.preprocess_latents(
                    noisy_model_input, prompt_embeds, _device, cond_dict
                )
                hidden_states, encoder_hidden_states, cond_dict = transformer.tokenize(
                    hidden_states,
                    encoder_hidden_states,
                    cond_dict,
                )
                lp_hidden_states = transformer.image_tokenize(noisy_less_preferred)

                noise = torch.cat([noise, noise], dim=0)
                timesteps = torch.cat([timesteps, timesteps], dim=0)
                latent_image = torch.cat([latent_image, less_preferred], dim=0)
                target = noise - latent_image
                
                latents_shape = latent_image.shape
                RoPE_embeds = torch.cat([RoPE_embeds, RoPE_embeds], dim=0)
                encoder_hidden_states = torch.cat([encoder_hidden_states, encoder_hidden_states], dim=0)
                hidden_states = torch.cat([hidden_states, lp_hidden_states], dim=0)
                for k, v in cond_dict.items():
                    cond_dict[k] = tensor_copy(v)

                ref_model_pred = transformer(
                    hidden_states=hidden_states,
                    encoder_hidden_states=encoder_hidden_states,
                    timestep=timesteps / 1000,
                    return_dict=False,
                    guidance=None,
                    cond_dict=cond_dict,
                    RoPE_embeds=RoPE_embeds,
                    patchified=True,
                    tokenized=True,
                    cond_lora_pairs = [["ref_ref", "layout_ref"]],
                    main_lora_name = "default_ref",
                    latents_shape=latents_shape,
                )[0]
                ref_losses = (ref_model_pred - target).pow(2).flatten(start_dim=1).mean(dim=1)
                ref_losses_w, ref_losses_l = ref_losses.chunk(2, dim=0)
                ref_diff = ref_losses_w - ref_losses_l

            with accelerator.accumulate(transformer):
            # Predict the noise residual
                model_pred = transformer(
                    hidden_states=hidden_states,
                    encoder_hidden_states=encoder_hidden_states,
                    timestep=timesteps / 1000,
                    return_dict=False,
                    guidance=None,
                    cond_dict=cond_dict,
                    RoPE_embeds=RoPE_embeds,
                    patchified=True,
                    tokenized=True,
                    cond_lora_pairs = [["ref", "layout"]],
                    main_lora_name = "default",
                    latents_shape=latents_shape,
                )[0]

                model_losses = (model_pred - target).pow(2).flatten(start_dim=1).mean(dim=1)
                model_losses_w, model_losses_l = model_losses.chunk(2, dim=0)
                model_diff = model_losses_w - model_losses_l
                
                scale_term = -0.5 * args.dpo_beta
                inside_term = scale_term * (model_diff - ref_diff)
                loss = -1 * F.logsigmoid(inside_term).mean()

                accelerator.backward(loss)

                if accelerator.sync_gradients:
                    params_to_clip = transformer.parameters()
                    accelerator.clip_grad_norm_(params_to_clip, args.max_grad_norm)
                
                optimizer.step()
                lr_scheduler.step()
                optimizer.zero_grad()

                winner_mse = model_losses_w.mean().item()
                loser_mse = model_losses_l.mean().item()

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
                    "mse_w": winner_mse,
                    "mse_l": loser_mse,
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