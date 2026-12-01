# 推送到 GitHub

这个目录已经是一个干净的 git 仓库（1 个 commit，10 个文件，约 176KB）。

## 方式 A：在 GitHub 网页建空仓库后推送

```bash
cd ~/dshws/lance-nvfp4-work
git remote add origin https://github.com/<用户名>/<仓库名>.git
git branch -M main
git push -u origin main
```

推送时会提示输入用户名 + Personal Access Token（GitHub 已不能用密码）。

## 方式 B：用 SSH

```bash
cd ~/dshws/lance-nvfp4-work
git remote add origin git@github.com:<用户名>/<仓库名>.git
git branch -M main
git push -u origin main
```

需要先把本机公钥加到 GitHub（当前机器没有 `~/.ssh` 密钥）。

## 内容一览

```
README.md                        量化结构逆向 + OOM 结论 + 复现步骤
PUSH.md                          本文件
comfyui-node/nvfp4.py            NVFP4 反量化实现（新增）
comfyui-node/vae.py              LazyWANVAE 补 vae_dtype
comfyui-node/vit.py              ViT 拆分加载
comfyui-node/lance.py            组装适配
comfyui-node/qwen_causal_lm.py   LLM 加载适配
comfyui-node/patched-loaders.diff  以上改动的完整 diff
meta/nvfp4_meta.json             量化元数据（block_size/scheme/per-weight 形状）
workflows/LANCE 3B All-in-One (8GB).json
workflows/LANCE 3B 视频编辑 (8GB).json
```

`.gitignore` 已排除 `*.safetensors` / `*.pth` / `*.ckpt`，不会误传权重。
