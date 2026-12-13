# CLDyN 目标检测复现执行记录

> 目标：在同一检测器下比较 VFN 融合图与 RSC 补偿融合图的 mAP，只报告相对变化。
> 本文记录云端实际执行的环境、数据修正、代码补丁、命令与资源策略。

## 1. 环境

- conda 环境 `cldyn`，Python 3.10
- torch 2.8.0+cu128 / torchvision 0.23.0+cu128 / kornia 0.8.2
- numpy 1.26.4 / scipy 1.15.3 / tensorboard 2.22.0 / setuptools 80.9.0
- GPU：RTX 3080 Ti 12GB；容器 cgroup 内存上限 30GB
- 代码：`enuinnn/CLDyN@7943dfb`；YOLOv5 v6.0（tarball，无 .git）
- 权重：`checkpoints/ckpt_VFN.pth`（2 block，34,761 参数）、`checkpoints/ckpt_RSC.pth`（bvb 4x32x256 bf16）

## 2. 数据事实修正（与交接文档不同）

上传的 M3FD_Detection 共 4200 对：

- **3926 对为 1024x768**
- **274 对为 8 种较小的原生尺寸**：880x520(49)、740x400(43)、780x420(41)、800x480(36)、480x360(34)、440x320(32)、400x280(23)、440x280(16)
- 全量核对 274 个 XML 的 `<size>` 与实际 Vis/Ir 尺寸完全一致；另抽查 300 个 1024x768 样本也无异常
- 因此标签按**每张图的原生尺寸**归一化，而不是统一缩放到 1024x768（交接文档 §2.2 的假设不成立）
- 框总数 **34407**，类别分布与官方一致：Car 18296、People 11477、Lamp 2405、Truck 1008、Bus 700、Motorcycle 521
- `<filename>` 与文件名不一致的问题按 XML stem 处理
- 8:2 划分（seed=42）：train 3360 / test 840；test 中 795 张 1024x768、45 张小尺寸

## 3. YOLOv5 v6.0 兼容补丁

| 问题 | 修改 |
|---|---|
| torch 2.8 默认 `weights_only=True` | `train.py`、`models/experimental.py`、`utils/general.py` 的 `torch.load` 加 `weights_only=False` |
| numpy>=1.20 移除 `np.int` | `utils/general.py`、`utils/datasets.py` 共 5 处改为 `np.int64` |
| torch 2.8 拒绝 long tensor 的 float clamp 边界 | `utils/loss.py::build_targets` 将边界改为 `int(gain[...].item())` |
| Pillow 10 移除 `FreeTypeFont.getsize` | `utils/plots.py` 改用 `getbbox` |
| requirements 要求 opencv-python | 改为 `opencv-python-headless` |
| v6.0 logger 硬依赖 tensorboard | 安装 tensorboard |
| setuptools 84 移除 pkg_resources | 固定 setuptools 80.9.0 |
| val.py 只打印 3 位有效数字 | 输出格式改为 5 位小数（仅影响报告精度） |
| val.py 默认 8 个 dataloader worker | `create_dataloader` 调用固定 `workers=2`（30GB 内存/CPU 约束） |

## 4. 脚本

| 脚本 | 作用 |
|---|---|
| `scripts/convert_m3fd.py` | XML→YOLO（按原生尺寸归一化）+ 8:2 划分 + 统计 |
| `scripts/fuse_m3fd.py` | 冻结 VFN 融合 IR/Vis；支持 split、断点续跑、bf16 |
| `scripts/train_rsc_od.py` | 裁剪版 Stage 2：冻结 VFN/YOLO，训练 RSC+BVB（bf16） |
| `scripts/rsc_od_infer.py` | 测试集补偿推理，输出 baseline/compensated 融合图 |
| `scripts/eval_map.sh` | 同一 `best.pt` 下双路 val.py 评测并汇总 delta |

注意：上游 `train_RSC.py`/`test_RSC.py` 使用的 `vfn.ir_e/vi_e/fb` 与实际 `models/VFN.py`
的 `ir_feb/vi_feb/frb2` 不一致（对应未发布的 `base_fusion_network.py`），脚本按实际类名实现。
另外 `models`/`utils` 与 YOLOv5 同名包冲突：脚本先导入仓库模块，清理 `sys.modules` 后再导入
YOLOv5；同时清理环境 PYTHONPATH 空项带来的 cwd 路径，避免 `yolov5/models` 遮蔽仓库 namespace 包。

## 5. 执行命令

```bash
# 标签转换
python scripts/convert_m3fd.py \
  --data-root /root/autodl-tmp/data/M3FD_Detection \
  --out /root/autodl-tmp/CLDyN/data/m3fd_yolo --seed 42 --test-ratio 0.2

# VFN 融合（先 4 进程分片并行；脚本会跳过已存在文件）
python scripts/fuse_m3fd.py --ir-dir <IR> --vis-dir <VIS> \
  --out-dir data/m3fd_yolo/images/train --split data/m3fd_yolo/splits/train.txt \
  --vfn checkpoints/ckpt_VFN.pth --dtype bfloat16
python scripts/fuse_m3fd.py ... --out-dir data/m3fd_yolo/images/test \
  --split data/m3fd_yolo/splits/test.txt ...

# Stage A：YOLOv5s
python yolov5/train.py --img 640 --batch 16 --epochs 100 \
  --data data/m3fd_yolo/m3fd.yaml --weights weights/yolov5s.pt \
  --project runs/train --name m3fd_base --workers 2 --device 0

# Stage B：RSC 重训
python scripts/train_rsc_od.py \
  --vfn checkpoints/ckpt_VFN.pth --yolo-weights runs/train/m3fd_base/weights/best.pt \
  --vis-train <VIS> --ir-train <IR> --labels-train data/m3fd_yolo/labels/train \
  --out checkpoints/rsc_od.pth --epochs 50 --batch-size 4 --workers 2 --save-every 1

# Stage C：补偿推理
python scripts/rsc_od_infer.py --vfn checkpoints/ckpt_VFN.pth --rsc checkpoints/rsc_od.pth \
  --yolo-weights runs/train/m3fd_base/weights/best.pt --vis-dir <VIS> --ir-dir <IR> \
  --split data/m3fd_yolo/splits/test.txt --out-dir data/m3fd_rsc/images/test

# Stage D：评测
bash scripts/eval_map.sh runs/train/m3fd_base/weights/best.pt 640 16
```

## 6. 资源策略（30GB 内存约束）

- 所有长任务用 `setsid nohup ... &` 放入独立会话，SSH/Claude 会话断开不会终止
- `OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2`
- YOLOv5 训练 `--workers 2` + `--cache disk`：预解码 `.npy`（约 3.5GB 磁盘），避免 PNG 解码占满 CPU
- RSC 训练 `--workers 2`、batch 4：GPU 约 5.2GB、cgroup 内存约 13GB
- 避免同时运行多个 GPU 任务；`.npy` 缓存用完即删

## 7. 结果

同一 `best.pt`、同一 840 张测试图、img 640、batch 16：

| 方法 | P | R | mAP@0.5 | mAP@0.5:0.95 |
|---|---|---|---|---|
| VFN baseline | 0.8818 | 0.7795 | 0.8358 | 0.5424 |
| RSC seed 42 | 0.8938 | 0.7715 | 0.8378 | 0.5448 |
| RSC seed 43 | 0.8975 | 0.7720 | 0.8378 | 0.5432 |
| RSC seed 44 | 0.8950 | 0.7746 | 0.8372 | 0.5429 |
| **RSC 均值** | **0.8954** | **0.7727** | **0.8376** | **0.5436** |
| **Δ 均值** | **+0.0136** | **−0.0068** | **+0.0018** | **+0.0012** |

- Stage A：100 epoch 完成；最终 epoch 验证 mAP50 0.8368 / mAP50-95 0.5427。
- Stage B：50 epoch 完成，最终训练 loss 0.2786，pen≈0.0006，峰值显存 8.26GB。
- Stage C：840 张补偿图，单进程 1.78 img/s，约 8 分钟。
- 3 个 gumbel seed 的 mAP50 增益 +0.0014~+0.0020，mAP50-95 增益 +0.0005~+0.0024，
  方向一致（precision 上升、recall 略降）。
- 每类 AP50：Motorcycle 稳定 +0.9~1.3，Lamp +0.4；Car/Bus/Truck 略降 <0.4。
- 与论文约 +2 mAP 的差距：本复现 baseline 已很高（0.8358 vs 论文 0.6076），且 RSC 训练中
  pen_loss≈5e-4，补偿幅度小（补偿图平均像素差约 1.4/255），提升空间有限。
- 补偿图与基线图的平均绝对像素差 1.4/255（44% 像素有变化），说明补偿并非恒等映射。

## 8. 评测口径与注意事项

- 检测器 `best.pt` 由同一 test split 作为 val 选出；baseline 与 RSC 使用同一权重，
  因此只比较相对变化，绝对值偏乐观，不可与论文 3150/525 划分直接比较
- RSC 推理沿用上游 `gumbel_softmax(hard=True)` 采样；用 seed 42/43/44 三组量化随机性，
  mAP50 增益稳定为正但幅度小
- 274 张原生小尺寸图会导致输入尺寸混合；YOLO 的 letterbox 与 RSC 训练时的 640x640
  resize 均可处理，但这是与"全部 1024x768"假设不同的数据处理方式
- 补偿图的色度 Cb/Cr 始终来自可见光，只有 Y 通道被 RSC 修改，与上游一致
