# VOC 实例分割 (detectron2) 使用说明

在 WSL 的 `d2` 环境里跑。所有命令都在 Windows PowerShell 里执行。

## 0. 前置检查

```powershell
wsl -d Ubuntu-22.04 -- /home/shen/miniforge3/envs/d2/bin/python -c "import detectron2,torch;print(detectron2.__version__, torch.__version__, torch.cuda.is_available())"
```

应该输出 `0.6 2.6.0+cu126 True`。

## 1. 先验证数据集（不训练，几秒钟）

```powershell
cd "D:\python\FILE\scientificProject1\deep learning"
wsl -d Ubuntu-22.04 -- /home/shen/miniforge3/envs/d2/bin/python voc_maskrcnn.py --check
```

预期输出：

```
[train] images=1463  objects=3508  matched=3456  skipped=1  match_rate=0.985
[val] images=1449  objects=3426  matched=3394  skipped=0  match_rate=0.991
CHECK OK
```

`match_rate` 约 0.99，那 1% 是 VOC 本身标注不准（XML 框和 mask 对不上），正常。

## 2. 先跑推理看效果（不训练，会下载 170 MB 权重）

```powershell
wsl -d Ubuntu-22.04 -- /home/shen/miniforge3/envs/d2/bin/python voc_predict.py --n 6
```

结果图在 `./output/voc_pred/`。这一步验证了「读图 → GPU 前向 → mask 输出 → 可视化」整条链路。

**注意**：这里用的是 COCO 预训练权重，它能识别 VOC 的 20 类（COCO 包含全部 VOC 类别），但没在 VOC 上微调过，效果只是"能用"。

## 3. 训练

```powershell
wsl -d Ubuntu-22.04 -- /home/shen/miniforge3/envs/d2/bin/python voc_maskrcnn.py --iters 3000 --batch 2
```

- `--batch 2`：8 GB 显存的安全值，约 4.5 GB 占用
- `--iters 3000`：VOC2012 trainval (2912 张) 上约 20–30 分钟
- 权重和日志在 `./output/voc_maskrcnn/`

想更快验证流程通不通，先跑 100 次迭代：

```powershell
wsl -d Ubuntu-22.04 -- /home/shen/miniforge3/envs/d2/bin/python voc_maskrcnn.py --iters 100 --batch 2
```

## 4. 评估

训练时每 500 次迭代会自动在 val 上跑 COCO 评测，结果写到 `output/voc_maskrcnn/inference/`。也可以手动：

```powershell
wsl -d Ubuntu-22.04 -- /home/shen/miniforge3/envs/d2/bin/python voc_maskrcnn.py --eval-only --weights ./output/voc_maskrcnn/model_final.pth
```

关注的指标：`segm/AP`（mask AP）、`bbox/AP`（框 AP）。

## 5. 用自己训练的权重可视化

```powershell
wsl -d Ubuntu-22.04 -- /home/shen/miniforge3/envs/d2/bin/python voc_predict.py --n 12 --score 0.4 --weights ./output/voc_maskrcnn/model_final.pth
```

---

## 数据集说明

`Pascal.voc/VOCdevkit` 下有两套：

| 年份 | SegmentationObject | Annotations | JPEGImages |
|---|---|---|---|
| VOC2007 | 422 | 5011 | 5011 |
| VOC2012 | 2913 | 17125 | 17125 |

**只有 SegmentationObject 里有的图才有实例 mask**。所以：
- 用 `ImageSets/Segmentation/*.txt`（脚本默认）→ 全部有 mask，无浪费
- 用 `ImageSets/Main/*.txt` → 大部分图没 mask，会被跳过

脚本已注册这些数据集名：

| 名称 | 图片 | 实例 |
|---|---|---|
| `voc_2012_train` | 1463 | 3456 |
| `voc_2012_val` | 1449 | 3394 |
| `voc_2012_trainval` | 2912 | 6850 |
| `voc_2007_trainval` | 422 | 1207 |
| `voc_all_trainval` | 3334 | 8057 |

## 标注格式关键点

`SegmentationObject/*.png` 是 `mode=P` 调色板图：
- 像素值 `1..N` = 实例编号
- `0` = 背景
- `255` = 忽略区域（边界）

**实例编号顺序和 XML 里 object 的顺序不完全一致**（实测 2913 张里约 0.3% 不一致）。所以脚本用 **IoU 匹配**（阈值 0.3）而不是靠顺序对齐，实测匹配率 99.0%。

## 显存参考（RTX 4060 Laptop 8 GB）

| IMS_PER_BATCH | 显存 | 备注 |
|---|---|---|
| 1 | ~2.8 GB | 稳 |
| 2 | ~4.5 GB | **推荐** |
| 4 | ~7.5 GB | 接近上限，可能 OOM |

## 常见问题

**Q: 报 `ModuleNotFoundError: No module named 'pkg_resources'`**

setuptools 82 删了这个模块。降到 81：

```bash
conda install -c conda-forge "setuptools=81.0.0" -y
```

**Q: 报 `conda: command not found`**

非交互式 shell 不加载 `.bashrc`。用 python 绝对路径：

```powershell
wsl -d Ubuntu-22.04 -- /home/shen/miniforge3/envs/d2/bin/python ...
```

**Q: 训练很慢 / 卡在 Loading data**

数据集在 `/mnt/d/`，跨文件系统读 2 万个小文件很慢。复制进 WSL：

```bash
mkdir -p ~/data && cp -r "/mnt/d/python/FILE/scientificProject1/deep learning/Pascal.voc" ~/data/
```

然后加 `--data-root ~/data/Pascal.voc/VOCdevkit`。实测能快 5–10 倍。

**Q: An exception occurred in telemetry logging**

无害。`iopath` 没装 `tmetry` 包，源码里 try/except 捕获后自动永久关闭。脚本开头已经帮你静音了。
