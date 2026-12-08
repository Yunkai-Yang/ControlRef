from typing import Any, Callable, Dict, List, Optional, Union

import inspect

from diffusers.pipelines.flux.pipeline_output import FluxPipelineOutput
from diffusers.utils.torch_utils import randn_tensor
from tqdm import tqdm

import numpy as np
import torch

def calculate_shift(
    image_seq_len,
    base_seq_len: int = 256,
    max_seq_len: int = 4096,
    base_shift: float = 0.5,
    max_shift: float = 1.15,
):
    m = (max_shift - base_shift) / (max_seq_len - base_seq_len)
    b = base_shift - m * base_seq_len
    mu = image_seq_len * m + b
    return mu

# def calculate_shift(image_seq_len: int, num_steps: int) -> float:
#     a1, b1 = 8.73809524e-05, 1.89833333
#     a2, b2 = 0.00016927, 0.45666666

#     if image_seq_len > 4300:
#         mu = a2 * image_seq_len + b2
#         return float(mu)

#     m_200 = a2 * image_seq_len + b2
#     m_10 = a1 * image_seq_len + b1

#     a = (m_200 - m_10) / 190.0
#     b = m_200 - 200.0 * a
#     mu = a * num_steps + b

#     return float(mu)

def retrieve_timesteps(
    scheduler,
    num_inference_steps: Optional[int] = None,
    device: Optional[Union[str, torch.device]] = None,
    timesteps: Optional[List[int]] = None,
    sigmas: Optional[List[float]] = None,
    **kwargs,
):
    if timesteps is not None and sigmas is not None:
        raise ValueError("Only one of `timesteps` or `sigmas` can be passed. Please choose one to set custom values")
    if timesteps is not None:
        accepts_timesteps = "timesteps" in set(inspect.signature(scheduler.set_timesteps).parameters.keys())
        if not accepts_timesteps:
            raise ValueError(
                f"The current scheduler class {scheduler.__class__}'s `set_timesteps` does not support custom"
                f" timestep schedules. Please check whether you are using the correct scheduler."
            )
        scheduler.set_timesteps(timesteps=timesteps, device=device, **kwargs)
        timesteps = scheduler.timesteps
        num_inference_steps = len(timesteps)
    elif sigmas is not None:
        accept_sigmas = "sigmas" in set(inspect.signature(scheduler.set_timesteps).parameters.keys())
        if not accept_sigmas:
            raise ValueError(
                f"The current scheduler class {scheduler.__class__}'s `set_timesteps` does not support custom"
                f" sigmas schedules. Please check whether you are using the correct scheduler."
            )
        scheduler.set_timesteps(sigmas=sigmas, device=device, **kwargs)
        timesteps = scheduler.timesteps
        num_inference_steps = len(timesteps)
    else:
        scheduler.set_timesteps(num_inference_steps, device=device, **kwargs)
        timesteps = scheduler.timesteps
    return timesteps, num_inference_steps

def prepare_latents(
    batch_size,
    num_channels_latents,
    latent_height,
    latent_width,
    dtype,
    device,
    generator,
    latents=None,
):  
    shape = (
        batch_size, num_channels_latents, latent_height, latent_width
    )
    if latents is None:
        latents = randn_tensor(shape, generator=generator, device=device, dtype=dtype)
    else:
        if latents.shape != shape:
            raise ValueError(f"Unexpected latents shape, got {latents.shape}, expected {shape}")
        latents = latents.to(device, dtype=dtype)
    return latents

@torch.no_grad
def batch_image_generation(
    transformer,
    vae,
    scheduler,
    image_processor,
    latent_decoder,
    prompt_embeds: Optional[torch.FloatTensor] = None,
    negative_prompt_embeds: Optional[torch.FloatTensor] = None,
    num_inference_steps: int = 28,
    height: int = 512,
    width: int = 512,
    joint_attention_kwargs: Optional[Dict[str, Any]] = None,
    generator: Optional[Union[torch.Generator, List[torch.Generator]]] = None,
    sigmas: Optional[List[float]] = None,
    guidance_scale: Optional[float] = None,
    true_cfg_scale: float = 1.0,
    output_type: Optional[str] = "pil",
    return_dict: bool = True,
    initial_latents: Optional[torch.Tensor] = None,
    cond_dict = None,
    patch_size: int = 2,
):
    vae_scale_factor = 2 ** (len(vae.config.block_out_channels) - 1)
    device = prompt_embeds.device
    lora_scale = (
            joint_attention_kwargs.get("scale", None) if joint_attention_kwargs is not None else None
    )
    _dtype = prompt_embeds.dtype

    # Prepare latent variables
    batch_size = prompt_embeds.shape[0]
    if initial_latents is None:
        latents_height = int(height) // vae_scale_factor
        latents_width = int(width) // vae_scale_factor
        latents = prepare_latents(
            batch_size,
            transformer.config.in_channels,
            latents_height // patch_size,
            latents_width // patch_size,
            _dtype,
            device,
            generator,
        )
    else:
        latents = initial_latents
    
    image_seq_len = latents.shape[-1] * latents.shape[-2]
    latent_dtype = latents.dtype

    sigmas = np.linspace(1.0, 1 / num_inference_steps, num_inference_steps) if sigmas is None else sigmas
    # mu = calculate_shift(image_seq_len, num_steps=num_inference_steps)
    mu = calculate_shift(
        image_seq_len,
        scheduler.config.get("base_image_seq_len", 256),
        scheduler.config.get("max_image_seq_len", 4096),
        scheduler.config.get("base_shift", 0.5),
        scheduler.config.get("max_shift", 1.15),
    )
    timesteps, num_inference_steps = retrieve_timesteps(
        scheduler,
        num_inference_steps,
        device,
        sigmas=sigmas,
        mu=mu,
    )
    num_warmup_steps = max(len(timesteps) - num_inference_steps * scheduler.order, 0)
    do_true_cfg = true_cfg_scale > 1 and negative_prompt_embeds is not None

    with tqdm(total=num_inference_steps) as progress_bar:
        for i, t in enumerate(timesteps):
            timestep = t.expand(latents.shape[0]).to(latents.dtype)

            noise_pred = transformer(
                hidden_states=latents,
                timestep=timestep / 1000,
                guidance=None,
                encoder_hidden_states=prompt_embeds,
                joint_attention_kwargs=joint_attention_kwargs,
                return_dict=False,
                cond_dict=cond_dict,
            )[0]

            if do_true_cfg:
                neg_noise_pred = transformer(
                    hidden_states=latents,
                    timestep=timestep / 1000,
                    guidance=None,
                    encoder_hidden_states=negative_prompt_embeds,
                    joint_attention_kwargs=joint_attention_kwargs,
                    return_dict=False,
                    cond_dict=cond_dict,
                )[0]
                noise_pred = neg_noise_pred + true_cfg_scale * (noise_pred - neg_noise_pred)
            
            latents = scheduler.step(noise_pred, t, latents, return_dict=False)[0]
            if latents.dtype != latent_dtype:
                latents = latents.to(dtype=latent_dtype)
            
            if i == len(timesteps) - 1 or ((i + 1) > num_warmup_steps and (i + 1) % scheduler.order == 0):
                progress_bar.update()

        if output_type == "latent":
            image = latents
        else:
            image = latent_decoder(latents)
            image = image_processor.postprocess(image, output_type=output_type)

        if not return_dict:
            return (image,)

        return FluxPipelineOutput(images=image)