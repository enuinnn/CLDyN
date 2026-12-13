# CLDyN 复现交接文档（云端继续）

> 目标：复现论文 **Customized Fusion (CVPR 2026)** 的核心闭环补偿机制在**目标检测**上的收益。
> 不追求论文绝对数值，只测量「同一个检测器下，VFN 融合图 vs RSC 补偿图」的 mAP 提升。
> 本地（WSL + RTX 5070 8GB）已完成环境验证、权重获取、数据勘察；剩余工作转移到云端 GPU 执行。

---

## 0. 结论与既定方案（不要重新讨论）

| 决策 | 内容 |
|---|---|
| 复现任务 | 仅目标检测（OD），M3FD 检测集 |
| 检测器训练域 | **方案 A**：在 VFN 融合后的训练图上训练 YOLOv5s（与论文"融合结果送入冻结检测器"一致） |
| 数据划分 | **8:2**，固定种子 → train 3360 / test 840（论文用 3150/525，不公开，不采用） |
| VFN | 使用作者权重，**冻结**，不重训 |
| YOLOv5s | **必须自训**（作者未发布检测器权重） |
| RSC + BVB | **必须重训**（作者 RSC 绑定其自身 YOLOv5s 的特征空间） |
| 预期 | 论文增益约 +2 mAP（0.6076 → 0.6304），我们只报告自测的相对变化 |

---

## 1. 云端环境布置

### 1.1 基础环境

```bash
conda create -n cldyn python=3.10 -y
conda activate cldyn
```

先看驱动版本：`nvidia-smi` 右上角的 CUDA Version。

```bash
# 驱动 >= 12.8（含 A100/H100/4090/3090 均可）
pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
# 若驱动 < 12.8，改装与驱动匹配的 cu126 / cu121 轮子即可，代码不依赖 cu128
```

其余依赖（PyPI 直连可能慢，用镜像）：

```bash
pip install -i https://pypi.tuna.tsinghua.edu.cn/simple \
  numpy==1.26.4 scipy pillow opencv-python-headless kornia setproctitle tqdm \
  gdown pandas seaborn thop pyyaml requests psutil matplotlib
```

本地已实测版本（可作参考）：torch 2.8.0+cu128 / torchvision 0.23.0 / kornia 0.8.2 / numpy 1.26.4 / scipy 1.15.3。

### 1.2 获取代码（注意：从 fork 拉，不是上游）

```bash
git clone https://github.com/enuinnn/CLDyN.git
cd CLDyN
git log --oneline -1   # 应为 7943dfb Fix upstream import bugs, restrict VFN test to FMB, add fusion metrics
```

该 commit 已包含上游的三处修复：

1. `utils/utils.py`：删除不存在的 `import args`
2. `models/dataset.py`：`segments2boxes` 改为 `read_label` 内局部导入（避免 test_VFN 因缺 yolo 模块崩溃）
3. `test_VFN.py`：数据集循环临时限制为 FMB（复现 OD 时可改回或另写脚本）

另含 `eval_metrics.py`（融合指标）与 `.gitignore`（已忽略 `data/`、`*.pdf`、`checkpoints/`、`results/`、`*.pth` 等）。
Windows 本地还有未提交的 `sanity_vfn.py`，云端可按下文 1.5 重建。

### 1.3 YOLOv5 v6.0

```bash
git clone --depth 1 --branch v6.0 https://github.com/ultralytics/yolov5.git
cd yolov5 && pip install -r requirements.txt
```

两个已知坑：

- **Arial.ttf**：v6.0 在 import 时会尝试从 `ultralytics.com` 下载字体，内网/受限网络会报 `HTTP Error 308`。解决：
  ```bash
  mkdir -p ~/.config/Ultralytics
  cp /usr/share/fonts/truetype/dejavu/DejaVuSans.ttf ~/.config/Ultralytics/Arial.ttf
  ```
  （任意 ttf 都可以，仅用于绘图）
- **预训练权重**（14.7MB）：
  ```bash
  wget https://github.com/ultralytics/yolov5/releases/download/v6.0/yolov5s.pt
  ```

> 注：`ultralytics.com/assets/yolov5s.pt` 和 `github.com/ultralytics/assets/...` 均为 404，必须用上面的 release 地址。

### 1.4 模型权重（Google Drive，gdown 直接下载）

```bash
mkdir -p checkpoints
cd checkpoints
gdown 1c-N0gG4_mTZvgyGaRCXVu9ECvN1qwn5l   # ckpt_VFN.pth (~179KB)
gdown 1mc3gQB4nGEG25sfvgQC1cyHBvDsdxB6G   # ckpt_RSC.pth (~937KB)
```

校验：

```python
import torch
ck = torch.load('checkpoints/ckpt_VFN.pth', map_location='cpu')
print(list(ck.keys()))                      # ['net']
ck2 = torch.load('checkpoints/ckpt_RSC.pth', map_location='cpu', weights_only=False)
print(ck2.keys())                           # dict_keys(['bvb','rsc_ir','rsc_vi'])
print(ck2['bvb'].shape, ck2['bvb'].dtype)   # torch.Size([4, 32, 256]) torch.bfloat16
```

**重要**：作者 VFN 权重是 **2 个 block**（`num_blocks=2`）；`train_VFN.py` 里写死 4 是上游 bug，不要用该脚本加载此权重。

### 1.5 最小自检（不依赖数据）

`python sanity_vfn.py`：

```python
import torch
from models.VFN import VFN

net = VFN(num_blocks=2)
net.load_state_dict(torch.load("checkpoints/ckpt_VFN.pth", map_location="cpu")["net"])
net.eval().cuda()
ir = torch.rand(1, 1, 768, 1024, device="cuda")
vi = torch.rand(1, 1, 768, 1024, device="cuda")
with torch.no_grad():
    out = net.forward_ER(ir, vi)
print(tuple(out.shape))                                  # (1, 1, 768, 1024)
print(sum(p.numel() for p in net.parameters()))          # 34761
```

YOLO hook 自检（在 yolov5 目录下）：

```python
import sys; sys.path.insert(0, '.')
import torch
from models.yolo import Model
m = Model('models/yolov5s.yaml', ch=3, nc=6).eval()
mods = dict(m.named_modules()); h = {}
mods['model.23.cv3'].register_forward_hook(lambda mod, i, o: h.__setitem__('f', o))
with torch.no_grad():
    m(torch.rand(1, 3, 768, 1024))
print(tuple(h['f'].shape))   # (1, 512, 24, 32)  ← 1/32 分辨率、512 通道
```

---

## 2. 数据获取

### 2.1 M3FD 检测集

- 官方 Google Drive 文件夹：`https://drive.google.com/drive/folders/1H-oO7bgRuVFYDcMGvxstT1nmy0WF_Y_6`
- 目标文件：`M3FD_Detection.zip`，**6,117,900,029 字节（5.70 GiB）**，file id `1C8kkYkj1Xls6UtvJ4h6UajiPcvaQ7eeI`
- 百度网盘备用：`https://pan.baidu.com/s/1GoJrrl_mn2HNQVDSUdPCrw?pwd=M3FD`

```bash
gdown 1C8kkYkj1Xls6UtvJ4h6UajiPcvaQ7eeI -O M3FD_Detection.zip
```

若 Google Drive 限流（本机实测会间歇返回 Quota 页面，HTTP 200 + 2040 字节 HTML），用 **8MB Range 分块 + 重试** 下载，每块间隔 3–6 秒；16MB 分块更容易触发限流。

包内结构（共 12603 项）：

```
Annotation/  4200 个 VOC XML
Ir/          4200 张红外 PNG（1024×768）
Vis/         4200 张可见光 PNG（1024×768）
```

**特性：所有 XML 都在压缩包最前面（约 1.9MB 压缩）**，即使图像没下完也能先做标签转换。

### 2.2 标注的三个坑（必须处理）

1. **2284 个 XML 的 `<filename>` 与文件名不一致**（如 `00001.xml` 内写 `2.png`）。→ **以 XML 文件名（stem）为准**，忽略 `<filename>`。
2. **274 个 XML（6.5%）记录的分辨率不是 1024×768**，涉及 1036 个框（3%）：

   | XML 尺寸 | 文件数 |
   |---|---|
   | 880×520 | 49 |
   | 740×400 | 43 |
   | 780×420 | 41 |
   | 800×480 | 36 |
   | 480×360 | 34 |
   | 440×320 | 32 |
   | 400×280 | 23 |
   | 440×280 | 16 |

   → 转换时按 `1024/W × 768/H` 缩放坐标（近似处理，报告需注明）。
3. 类目总数应为 **34407**（官方数字）。分布：Car 18296、People 11477、Lamp 2405、Truck 1008、Bus 700、Motorcycle 521。

### 2.3 标签转换 + 划分（第 2 步，可先做）

建议脚本 `scripts/convert_m3fd.py`：

- 遍历 `Annotation/*.xml`，输出 `labels/NNNNN.txt`（YOLO 格式：`cls cx cy w h`，归一化到 0–1）
- 类别索引固定为：`0 People, 1 Car, 2 Bus, 3 Motorcycle, 4 Lamp, 5 Truck`
- 固定随机种子（如 42）从 4200 中抽 840 作 test，其余 3360 作 train，写出 `train.txt` / `test.txt`
- 自检：总框数 34407；每个 stem 在 `Ir/` 和 `Vis/` 中都存在

---

## 3. 代码缺口与要写的脚本

云端仓库缺以下内容（本地也只写了 `eval_metrics.py`）：

| 文件 | 作用 | 关键接口 |
|---|---|---|
| `scripts/convert_m3fd.py` | XML→YOLO + 8:2 划分 | 输出 `data/m3fd_yolo/{images,labels}/{train,test}` + `m3fd.yaml` |
| `scripts/fuse_m3fd.py` | 用 VFN 融合指定目录的 IR/Vis | 输入 `Ir/`、`Vis/`，输出 `fused/`；`VFN(num_blocks=2)`，`forward_ER` |
| `scripts/train_rsc_od.py` | 裁剪版 stage 2（仅检测） | 见 §4.2 |
| `scripts/rsc_od_infer.py` | 补偿推理，输出补偿后融合图 | 见 §4.3 |
| `scripts/eval_map.sh` | 调 YOLOv5 val.py 出 mAP | 见 §4.4 |

**注意**：不要直接用 `test_RSC.py` / `train_RSC.py`——它们顶层 import 了 `ctdnet`、`segformer`、`yolo` 三个不存在的包；`test_RSC.py:202` 还引用了不存在参数 `args.bfn_ckpt_dir`。

---

## 4. 执行流程

### 4.1 融合训练集（Stage A 输入）

```bash
python scripts/fuse_m3fd.py --ir data/M3FD_Detection/Ir --vis data/M3FD_Detection/Vis \
    --out data/fused --vfn checkpoints/ckpt_VFN.pth
```

- 输入 1024×768，VFN 显存约 0.57GB，单卡吞吐约 5 张/秒
- 全量 4200 对约 15 分钟
- 自检：输出张量形状与输入一致，范围 [0,1]；存 PNG 时经 `utils.ycbcr2rgb` 还原彩色

### 4.2 训练检测器（Stage A）

`data/m3fd_yolo/m3fd.yaml`：

```yaml
path: /root/CLDyN/data/m3fd_yolo
train: images/train
val: images/test
names:
  0: People
  1: Car
  2: Bus
  3: Motorcycle
  4: Lamp
  5: Truck
```

```bash
# 先 1 epoch smoke test 确认数据管线
python yolov5/train.py --img 640 --batch 16 --epochs 1 --data data/m3fd_yolo/m3fd.yaml \
    --weights yolov5s.pt --project runs/train --name smoke

# 全量
python yolov5/train.py --img 640 --batch 16 --epochs 100 --data data/m3fd_yolo/m3fd.yaml \
    --weights yolov5s.pt --project runs/train --name m3fd_base
```

- 本地 8GB 可跑；云端可把 batch 提到 32
- 预计 2–4 小时（RTX 5070 级别）
- 产出 `runs/train/m3fd_base/weights/best.pt`，后续 baseline 与 ours 都用它

### 4.3 重训 RSC（Stage B）

`scripts/train_rsc_od.py` 的实现要点（从 `train_RSC.py` 裁剪）：

1. **去掉** `ctdnet`、`segformer` 的 import 及其数据集/损失；只保留 OD 分支
2. 数据：`TrainDataset_od`（`models/dataset.py`）读融合图 + `labels/`；把融合图同时作为 vi/ir 传入，或简化数据集只返回一张图
3. 冻结 `VFN` 和 YOLOv5s：`to_inference()`（`utils.utils`）
4. 可训练：`rsc_ir`、`rsc_vi`（`models/RSC.py`，`num_blocks=1`）+ BVB
   ```python
   bvb = utils.make_bank(256, 32 * 4, dtype=torch.bfloat16, device=device).view(4, 32, 256)
   optimizer = torch.optim.Adam(
       [{'params': rsc_ir.parameters()}, {'params': rsc_vi.parameters()}, {'params': bvb}],
       lr=0.01, weight_decay=1e-4)
   ```
5. 每步前向（照抄 `train_RSC.py::each_step` 的 OD 分支）：
   - VFN 逐层 `forward_obo`，在 `i=0` 处用 `rsc_ir/rsc_vi.forward_obo(bvb, task_f, feature, 0)` 补偿
   - `task_f`：YOLO 在**未补偿**融合图上前向，hook `model.model.23.cv3`
   - 补偿后融合图 → YOLO 前向 → `ComputeLoss`
   - `pen_loss = relu(t_loss_after - t_loss_before)`，`loss += 5 * pen_loss`
6. 单任务时 CAGrad 退化为普通梯度，`solve_cagrad` 可跳过
7. **dtype 注意**：原代码 `torch.set_default_tensor_type(torch.cuda.BFloat16Tensor)` 在 torch 2.8 已弃用/可能报错。改用显式 `.bfloat16()` 或 `torch.autocast('cuda', dtype=torch.bfloat16)`；BVB 必须是 bf16，A2SI 内部原型也是 bf16，混 fp32 会 dtype 报错
8. 超参：`batch=4`、`Epoch=50`、`lr=0.01`、`lam=0.5`、`num_blocks=2`（RSC 内部 1 层）、`embed_dim=256`、`vector_num=32`、`filter_num=4`、`set_num=4`、`inC=8`
9. 产出 `rsc_od.pth`，key 与作者权重一致：`{'rsc_ir','rsc_vi','bvb'}`

**省时对照（可选，10 分钟）**：训练检测器后，先用作者 `ckpt_RSC.pth` 零成本跑一遍补偿推理，观察增益；再与重训 RSC 对比。

### 4.4 补偿推理

`scripts/rsc_od_infer.py`（照抄 `test_RSC.py::test` 的 OD 分支）：

```
输入 IR/Vis 测试对
  → YCbCr 分解，取 Y
  → VFN.forward_ER 得 baseline 融合图（保存）
  → YOLO(fused) 前向，hook 'model.model.23.cv3' 得 task_f
      （原文会把输入 pad 到 32 的倍数，保持）
  → VFN 逐层 forward_obo，i=0 时 RSC 补偿，i=1 正常
  → fusion + fb 逐层 → 补偿后融合图
  → ycbcr2rgb 保存
```

产出目录建议：`results/od/{vfn, rsc}/`，文件名与测试图像一致。

### 4.5 评测

把两组融合图分别整理成 YOLO 目录（`images/test` + `labels/test`），用同一个 `best.pt`：

```bash
python yolov5/val.py --weights runs/train/m3fd_base/weights/best.pt \
    --data data/m3fd_yolo/m3fd_vfn.yaml --img 640 --task val --name vfn_base
python yolov5/val.py --weights runs/train/m3fd_base/weights/best.pt \
    --data data/m3fd_yolo/m3fd_rsc.yaml --img 640 --task val --name rsc_base
```

记录：mAP50、mAP50-95、每类 AP。两组必须用同一权重、同一标签、同一 img size。

---

## 5. 建议目录结构

```
CLDyN/
├── checkpoints/            # ckpt_VFN.pth, ckpt_RSC.pth
├── data/
│   ├── M3FD_Detection/     # Ir/ Vis/ Annotation/
│   ├── m3fd_yolo/          # images/{train,test}, labels/{train,test}, *.yaml
│   └── fused/              # train/ test/
├── yolov5/                 # v6.0
├── scripts/                # 上述 4 个脚本
└── results/                # 融合图、评测结果
```

`.gitignore` 已忽略 `data/`、`checkpoints/`、`results/`、`*.pth`、`*.pdf`。

---

## 6. 时间估算（单卡 24GB 级别）

| 阶段 | 时间 |
|---|---|
| 环境 + 代码 + 权重 | 30 分钟 |
| M3FD 下载 + 解压 | 20–60 分钟（云端带宽通常远好于本地） |
| 标签转换 + 划分 | 30 分钟 |
| VFN 融合 4200 对 | 15 分钟 |
| YOLOv5s 训练 100 epoch | 2–4 小时 |
| RSC 重训 50 epoch | 2–3 小时 |
| 补偿推理 840 对 | 10 分钟 |
| 评测 | 10 分钟 |

---

## 7. 风险与注意事项

1. **RSC 必须重训**：作者 RSC 绑定其自身 YOLOv5s 的 `layer23.cv3` 特征分布；直接用我们的检测器，增益不可靠。重训后 baseline/ours 共享同一检测器，归因才成立。
2. **标注近似**：274 个 XML 分辨率不一致，按比例缩放是近似；3% 的框受影响，报告中写明。
3. **划分自定**：论文 3150/525 不公开，我们 8:2 的绝对值不可与论文比较，只报告相对变化。
4. **YOLOv5 v6.0 + torch 2.8**：本地只验证了建模与前向/hook，训练路径未跑过。先跑 1 epoch smoke test；若报 `torch.cuda.amp` 或检测头相关错误，可换 v7.0 或打补丁。
5. **不要用 `train_VFN.py`**：它按 4 block 建网，与发布的 2 block 权重不匹配。
6. **Google Drive 限流**：下载 M3FD/权重时若返回 2040 字节 HTML，改用 gdown 或 8MB Range 分块 + 重试。
7. **Git 推送凭据**：云端推送 fork 需配置 SSH key 或 PAT（`https://<login>:<token>@github.com/...` 一次性使用，勿写入 remote）。

---

## 8. 当前未完成事项（本地）

- M3FD 图像下载停在 5.5%（约 0.34/6.12GB），未完成；云端重新下载即可
- 标签转换、训练、推理脚本尚未编写（本文件 §3 给了接口与要点）
- FMB 测试集与融合指标已跑通（本任务不再需要，留作对照：QABF 0.7086 vs 论文 0.7124）
