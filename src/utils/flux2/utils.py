from einops import rearrange


def patchify_latents(latents, patch_size: int = 2):
    return rearrange(
        latents, 'b c (h p1) (w p2) -> b (c p1 p2) h w', p1=patch_size, p2=patch_size
    ) # [B, C, H * pS, W * pS] -> [B, C * pS * pS, H, W]


def unpatchify(latents, patch_size: int = 2):
    return rearrange(
        latents, 'b (c p1 p2) h w -> b c (h p1) (w p2)', p1=patch_size, p2=patch_size
    )