# LANCE 3B · NVFP4 在 ComfyUI 上的 8GB 实践

ByteDance LANCE（3B 激活 / ~9B 总参 MoE，Qwen2MoT LLM + Qwen2.5-VL ViT + Wan2.2 VAE）
的 **NVFP4 单文件量化**在 ComfyUI 里跑通的改动、工作流与踩坑记录。

## 结论先看

| 项 | 结果 |
|---|---|
| 图像任务（t2i / image_edit / x2t_image） | ✅ 能加载，可跑 |
| 视频任务（t2v / i2v / video_edit） | ❌ **8GB 爆显存** |
| 原因 | 49 帧 848×480 时已分配 6.03 GiB / 上限 7.59 GiB，再要 302 MiB 即 OOM |

爆点不在权重（`--fast-disk` 已把权重流式化），而在 **LLM 的 MLP 激活**：
`Qwen2ForCausalLM` 常驻 5682MB + `ViT` 1275MB + `WanVAE` 1344MB = 8.3GB，
超过 7.59GB 上限，激活无处落脚。

## 权重来源

| 文件 | 体积 | 来源 |
|---|---|---|
| `nvfp4_state_dict.safetensors` | 6,928,267,328 B | HF `Reza2kn/Lance-3B-Video-NVFP4` |
| `Wan2.2_VAE.pth` | 2,818,839,170 B | ModelScope `AI-ModelScope/Lance` |
| `llm_config.json` / `tokenizer.json` / `vocab.json` / `merges.txt` | 小文件 | 同上 `Lance_3B_Video/` |

目录布局（`ComfyUI/models/lance/`）：

```
lance/
├── Lance_3B_Video/
│   ├── model.safetensors -> ../nvfp4_state_dict.safetensors
│   ├── llm_config.json  generation_config.json  tokenizer.json  vocab.json  merges.txt
│   └── nvfp4_meta.json
├── Lance_3B -> Lance_3B_Video          # 图像任务的路径（Lance Args 按 task 自动选）
├── Qwen2.5-VL-ViT/
│   ├── vit.safetensors -> ../nvfp4_state_dict.safetensors
│   └── config.json
└── Wan2.2_VAE.pth
```

## NVFP4 文件结构（逆向结果）

原始表头 2419 个张量：

| 后缀 | 数量 | dtype | 含义 |
|---|---|---|---|
| `weight` | 524 | BF16 | norm / embedding / 未量化层 |
| `qweight` | 504 | U8 | 打包 fp4，1 字节 = 2 个值 |
| `scales_fp8` | 504 | U8 | 每 16 元素的块缩放（fp8_e4m3 字节） |
| `scales_bf16` | 504 | BF16 | 同上，bf16 解码后的副本 |
| `bias` | 382 | BF16 | |

**关键校验**：`scales_fp8.view(float8_e4m3fn)` 与 `scales_bf16` 的相对误差均值 2.2%、
6% 容差内 100% 一致 —— 证明 `scales_bf16` 就是 fp8 缩放的反量化结果。

**元素顺序**：交错——低 4 位 = 偶数位，高 4 位 = 奇数位。
用原始 fp32 权重做参照交叉验证，相关系数 **+0.953**；
其它假设（高 4 位优先、前半/后半拼接）相关系数 ≈ 0。

**未解的部分**：块缩放需要一个约 **1/6** 的系数才能对上原始标准差
（反量化 std 0.562 vs 原始 0.087）。按最小二乘每行拟合得到 0.1505 且行间稳定，
但按 1/6 与 1/6.635 的结果互相矛盾，说明还有一层没还原干净。
`nvfp4_meta.json` 里记录了 `block_size=16`、`scheme=nvfp4_e2m1_block_fp8scale`、
以及 per-weight 的形状表，可用于继续核对。

## ComfyUI 插件改动

基于 `SteveImmanuel/comfyui-lance-aio`，改了 4 个文件 + 新增 1 个：

| 文件 | 改动 |
|---|---|
| `nodes/nvfp4.py` | **新增**。读 qweight + scales 并逐层反量化成 bf16 |
| `nodes/qwen_causal_lm.py` | 支持从 nvfp4 文件加载 LLM |
| `nodes/vit.py` | 从同一文件里拆出 `vit_model.*`（390 个张量）喂给 ViT |
| `nodes/lance.py` | 组装时适配 |
| `nodes/vae.py` | `LazyWANVAE` 补 `vae_dtype` 属性 + `__getattr__` 透传（上游缺这个属性会直接崩） |

完整 diff 见 `comfyui-node/patched-loaders.diff`。

## 工作流

| 文件 | 用途 |
|---|---|
| `workflows/LANCE 3B All-in-One (8GB).json` | 7 种任务共用一个图，改 `task` 切换 |
| `workflows/LANCE 3B 视频编辑 (8GB).json` | 视频编辑（video_edit），带 image_edit 支线 |

## 复现

1. 下权重按上面目录摆好（`model.safetensors` 用软链指向 nvfp4 文件）
2. 装 `comfyui-lance-aio`，用本仓库的 `comfyui-node/*` 覆盖对应文件
3. 装依赖：`imageio`、`decord==0.6.0`（缺 decord 会让整个插件导入失败）
4. 导入工作流，`low_memory=True`

## 已知限制

- **视频任务在 8GB 上不可用**（本文核心结论）
- `nvfp4_meta.json` 的 `tasks_calibrated` 只有 `x2t_image` / `t2i`，视频任务的 AWQ 校准不完整
- LANCE **无音频输出**（`LanceGeneration` 只返回 IMAGE）
- `Lance Text Video Prompt` 只接受 VIDEO，**没有「视频 + 参考图」双条件**；
  需要图像+视频参考请用 HY-OmniWeaving 的 `tiv2v`，或 MiniMax H3 的 Ref2VA
- `LazyWANVAE` 只透传了 `encode`/`decode`/`vae_dtype`，其它属性靠 `__getattr__` 兜底

## 许可

本仓库的代码改动无附加限制：`comfyui-node/*.py` 是 `SteveImmanuel/comfyui-lance-aio` 的修改副本，该插件本身的许可证以上游仓库为准，使用前请自行核对。
LANCE 权重 Apache-2.0（`bytedance-research/Lance`）；
NVFP4 量化由 `Reza2kn` 完成，请遵循其仓库说明。
