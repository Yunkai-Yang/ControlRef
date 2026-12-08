import torch

from .utils import patchify_latents, unpatchify

def image_processor_warper(vae, dtype, device, patch_size: int = 2):
    latents_bn_mean = vae.bn.running_mean.view(1, -1, 1, 1).to(device, dtype)
    latents_bn_std = torch.sqrt(vae.bn.running_var.view(1, -1, 1, 1) + vae.config.batch_norm_eps).to(
        device, dtype
    )
    
    def encode_image(image):
        image = vae.encode(image.to(device, dtype)).latent_dist.mode()
        image = patchify_latents(image, patch_size)
        return (image - latents_bn_mean) / latents_bn_std

    def decode_image(latents):
        latents = latents * latents_bn_std + latents_bn_mean
        latents = unpatchify(latents, patch_size)
        return vae.decode(latents, return_dict=False)[0]

    return encode_image, decode_image