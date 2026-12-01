import comfy.utils
import torch
from comfy.sd import VAE

from ..constants import LATENT_FORMAT


class LazyWANVAE:
    def __init__(self, ckpt_path):
        self.ckpt_path = ckpt_path
        self.crop_input = False
        self._vae = None

    def _load(self):
        if self._vae is None:
            sd = comfy.utils.load_torch_file(self.ckpt_path)
            vae = VAE(sd=sd)
            vae.throw_exception_if_invalid()
            vae.crop_input = self.crop_input
            self._vae = vae
        return self._vae

    @property
    def vae_dtype(self):
        return self._load().vae_dtype

    def __getattr__(self, name):
        # 其余属性（first_stage_model / vae_output_dtype 等）统一委托给真正的 VAE
        if name.startswith("_") or name == "ckpt_path":
            raise AttributeError(name)
        return getattr(self._load(), name)

    def encode(self, *args, **kwargs):
        return self._load().encode(*args, **kwargs)

    def decode(self, *args, **kwargs):
        return self._load().decode(*args, **kwargs)


class WANVAELoader:
    CATEGORY = "Lance"
    RETURN_TYPES = ("VAE",)
    FUNCTION = "load"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "ckpt_path": ("STRING",),
            }
        }

    def load(self, ckpt_path):
        return (LazyWANVAE(ckpt_path),)


class ComfyVAEAdapter:
    def __init__(self, vae: VAE):
        self.vae = vae
        self.vae.crop_input = False  # fix rounding dim

    @torch.no_grad()
    def vae_encode(self, samples: torch.Tensor, **kwargs):
        # follows modeling/vae/wan/model.py vae_encode for compatibility
        latents = []
        for x in samples:  # [C,T,H,W] in [-1,1]
            pixels = (x.movedim(0, -1).unsqueeze(0) + 1.0) / 2.0  # -> [1,T,H,W,C] in [0,1]
            z = self.vae.encode(pixels)  # [1,48,t,h,w] raw; comfy stages + tiles on OOM
            z = LATENT_FORMAT.process_in(z)  # (z - mean) / std, matching Lance's normalization
            latents.append(z.squeeze(0).movedim(0, -1).to(device=x.device, dtype=getattr(self.vae, "vae_dtype", torch.bfloat16)))  # [t,h,w,48]
        return latents
