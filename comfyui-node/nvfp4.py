import json
import logging
import os.path as osp
from dataclasses import dataclass

import comfy.utils
import torch
import torch.nn.functional as F
from comfy.ops import mixed_precision_ops, run_every_op
from comfy.quant_ops import QuantizedTensor, QuantizedLayout, register_layout_class
from comfy_kitchen.tensor.base import BaseLayoutParams
from safetensors import safe_open


_QuantOps = mixed_precision_ops(compute_dtype=torch.bfloat16)
_QUANT_SUFFIXES = (".qweight", ".scales_fp8", ".scales_bf16")


class LanceNVFP4Layout(QuantizedLayout):
    @dataclass(frozen=True)
    class Params(BaseLayoutParams):
        block_scale: torch.Tensor

        def _tensor_fields(self):
            return ["scale", "block_scale"]

        def _validate_tensor_fields(self):
            if isinstance(self.scale, torch.Tensor):
                object.__setattr__(self, "scale", self.scale.to(dtype=torch.float32))

    @classmethod
    def quantize(cls, tensor, **kwargs):
        raise NotImplementedError("Lance NVFP4 does not support requantization")

    @classmethod
    def dequantize(cls, qdata, params):
        codes = torch.stack((qdata & 0xF, qdata >> 4), dim=-1).reshape(params.orig_shape)
        lut = torch.tensor(
            [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
             -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
            device=qdata.device,
            dtype=params.orig_dtype,
        ).unsqueeze(1)
        values = F.embedding(codes.int(), lut).squeeze(-1)
        values = values.reshape(params.orig_shape[0], -1, 16)
        values *= params.block_scale.unsqueeze(-1)
        return values.reshape(params.orig_shape)

    @classmethod
    def get_plain_tensors(cls, qtensor):
        return qtensor._qdata, qtensor._params.scale, qtensor._params.block_scale

    @classmethod
    def state_dict_tensors(cls, qdata, params):
        return {"": qdata, "_scale": params.block_scale, "_scale_2": params.scale}

    @classmethod
    def get_logical_shape_from_storage(cls, storage_shape):
        return storage_shape[0], storage_shape[1] * 2


register_layout_class("LanceNVFP4Layout", LanceNVFP4Layout)


class WeightOnlyNVFP4Linear(_QuantOps.Linear):
    def forward(self, input, *args, **kwargs):
        run_every_op()
        return self.forward_comfy_cast_weights(
            input,
            compute_dtype=input.dtype,
            weight_only_quant=True,
        )


def is_nvfp4_checkpoint(ckpt_dir):
    return osp.isfile(osp.join(ckpt_dir, "nvfp4_meta.json"))


def is_nvfp4_file(ckpt_path):
    with safe_open(ckpt_path, framework="pt", device="cpu") as f:
        return any(k.endswith(".qweight") for k in f.keys())


def _assign_tensor(modules, parameters, name, target, src, device):
    if target.shape != src.shape:
        raise RuntimeError(f"shape mismatch for {name}: model={tuple(target.shape)} checkpoint={tuple(src.shape)}")
    value = src.to(device)
    if not target.is_meta:
        target.data.copy_(value)
        return
    parent_name, _, attr = name.rpartition(".")
    parent = modules[parent_name]
    if name in parameters:
        setattr(parent, attr, torch.nn.Parameter(value, requires_grad=target.requires_grad))
    else:
        parent._buffers[attr] = value


def _check_materialized(model):
    meta = [name for name, p in model.named_parameters() if p.is_meta]
    if meta:
        raise RuntimeError(f"weights left on meta device: {meta[:8]}")


def load_nvfp4_language_model(language_model, ckpt_dir, device):
    ckpt_path = osp.join(ckpt_dir, "model.safetensors")
    with open(osp.join(ckpt_dir, "nvfp4_meta.json"), encoding="utf-8") as f:
        meta = json.load(f)["per_weight"]

    state = comfy.utils.load_torch_file(ckpt_path)
    keys = set(state)
    modules = dict(language_model.named_modules())
    loaded = 0
    for weight_key, info in meta.items():
        module_name = weight_key[len("language_model.") : -len(".weight")]
        parent_name, attr = module_name.rsplit(".", 1)
        old = getattr(modules[parent_name], attr)
        new = WeightOnlyNVFP4Linear(
            info["shape"][1],
            info["shape"][0],
            bias=old.bias is not None,
            device=device,
            dtype=torch.bfloat16,
        )
        base = weight_key[: -len(".weight")]
        params = LanceNVFP4Layout.Params(
            scale=torch.ones((), dtype=torch.float32),
            block_scale=state[base + ".scales_bf16"],
            orig_dtype=torch.bfloat16,
            orig_shape=tuple(info["shape"]),
        )
        new.quant_format = "nvfp4"
        new.layout_type = "LanceNVFP4Layout"
        new.weight = torch.nn.Parameter(
            QuantizedTensor(state[base + ".qweight"], "LanceNVFP4Layout", params),
            requires_grad=False,
        )
        if base + ".bias" in keys:
            new.bias = torch.nn.Parameter(state[base + ".bias"], requires_grad=False)
        setattr(modules[parent_name], attr, new)
        loaded += 1

    targets = dict(language_model.named_buffers())
    parameters = dict(language_model.named_parameters())
    targets.update(parameters)
    passed = 0
    for key in keys:
        if not key.startswith("language_model.") or key.endswith(_QUANT_SUFFIXES):
            continue
        base, suffix = key.rsplit(".", 1)
        if suffix == "bias" and base + ".qweight" in keys:
            continue
        name = key[len("language_model.") :]
        target = targets.get(name)
        if target is None:
            continue
        _assign_tensor(modules, parameters, name, target, state[key], device)
        passed += 1

    _check_materialized(language_model)
    logging.info("[Lance NVFP4] loaded %d quantized linears and %d pass-through tensors", loaded, passed)


def load_nvfp4_vit(vit, ckpt_path, device):
    state = comfy.utils.load_torch_file(ckpt_path)
    prefix = "vit_model."
    modules = dict(vit.named_modules())
    targets = dict(vit.named_buffers())
    parameters = dict(vit.named_parameters())
    targets.update(parameters)
    loaded = 0
    for key in state:
        if not key.startswith(prefix):
            continue
        name = key[len(prefix) :]
        target = targets.get(name)
        src = state[key]
        if target is None:
            parent_name, _, attr = name.rpartition(".")
            parent = modules.get(parent_name)
            if parent is None or not hasattr(parent, attr):
                raise RuntimeError(f"unexpected ViT tensor: {name}")
            setattr(parent, attr, torch.nn.Parameter(src.to(device), requires_grad=False))
        else:
            _assign_tensor(modules, parameters, name, target, src, device)
        loaded += 1
    if loaded == 0:
        raise RuntimeError(f"no vit_model tensors in {ckpt_path}")
    _check_materialized(vit)
    logging.info("[Lance NVFP4] loaded %d ViT tensors", loaded)


def load_nvfp4_glue(lance, ckpt_path):
    state = comfy.utils.load_torch_file(ckpt_path)
    modules = dict(lance.named_modules())
    parameters = dict(lance.named_parameters())
    targets = dict(lance.named_buffers())
    targets.update(parameters)
    expected = {
        name for name in targets
        if not name.startswith(("language_model.", "vit_model."))
        and name != "latent_pos_embed.pos_embed"
    }
    loaded = set()
    unexpected = []
    for key in state:
        if key.startswith(("language_model.", "vit_model.")) or key == "latent_pos_embed.pos_embed":
            continue
        target = targets.get(key)
        if target is None:
            unexpected.append(key)
            continue
        _assign_tensor(modules, parameters, key, target, state[key], "cpu")
        loaded.add(key)
    return sorted(expected - loaded), unexpected
