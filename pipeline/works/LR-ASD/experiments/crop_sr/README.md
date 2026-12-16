# crop_sr

在 `crop_video` 的裁剪与 resize 之间插入超分/复原，比较其对 ASD 结果的影响。

退化实测依据见 [../degradation_profile/README.md](../degradation_profile/README.md)：全片无传感器噪声可降，退化是**压缩伪影 + 欠曝 + 上采样**，故本组实验只做复原/超分，不做降噪。

**几何不变**：增强器只改像素，`bs` / `cropScale` 不动。各臂喂给 ASD 的取景与 baseline 完全一致，logit 变化不可能来自重新取景。

## 实验臂

baseline 直接用既有结果 `$RESULTS_ROOT/pipeline_retinaface`（`CROP_SR=none CROP_LOSSLESS=0`，即上游默认路径），不重跑。

| # | `CROP_SR` | `CROP_LOSSLESS` | 回答什么 |
| ---: | --- | ---: | --- |
| — | `none` | 0 | **baseline**，既有结果 |
| 1 | `lanczos` | 1 | 免费招数够不够 |
| 2 | `realesrgan` | 1 | 工程默认锚点 |
| 3 | `keep` | 1 | SOTA，视频人脸时序一致 |

臂 1 同时含「换插值核」与「无损写出」两个零成本改动。若它已吃掉大部分收益，臂 2/3 可省。

## 环境变量

| 变量 | 默认 | 说明 |
| --- | --- | --- |
| `CROP_SR` | `none` | `none` / `lanczos` / `realesrgan` / `keep` |
| `CROP_SR_MODEL_ROOT` | 空 | 权重目录，`realesrgan` 与 `keep` 必填 |
| `CROP_SR_MODEL_NAME` | 空 | 留空用各自默认权重名 |
| `CROP_SR_MIN_UPF` | `0.0` | 上采样倍率低于此值跳过增强；**0 表示永不跳过** |
| `CROP_LOSSLESS` | `0` | 1 则 pycrop 用 FFV1 写出 |
| `CROP_SR_HALF` | `0` | Real-ESRGAN 用 fp16 |
| `KEEP_REPO` | 空 | KEEP 仓库根目录，`keep` 必填 |
| `CROP_KEEP_ALIGN` | `aligned` | `aligned` / `detect` |
| `CROP_KEEP_CHUNK` | `20` | KEEP 每次处理的帧数 |
| `CROP_KEEP_OVERLAP` | `4` | 相邻块的重叠帧数，仅用于预热递归状态 |
| `CROP_KEEP_ARCH` | 空 | 覆盖架构 kwargs 的 JSON 路径 |

### 选卡

`CUDA_VISIBLE_DEVICES=N` 加在变量前缀里即可，`run_inference.sh` 会继承（默认 0）。

> 换到别的物理卡时 **`YOLO_DEVICE` 要保持 `0`**。它被 `run_pipeline.sh` 作为 `--device` 传给 YOLO，是**可见集合内的序号**——`CUDA_VISIBLE_DEVICES=2 YOLO_DEVICE=2` 会因可见集合里只有一张卡而报错，正确写法是 `CUDA_VISIBLE_DEVICES=2 YOLO_DEVICE=0`。

机器有 4 张 TITAN RTX，不同臂可分卡并行。

## 准备

```bash
source /home/ubuntu/hdd3/cqq/miniconda3/etc/profile.d/conda.sh
conda activate faceid

export REPO_ROOT=/home/ubuntu/hdd3/cqq/hw/0814
export MODEL_ROOT=/home/ubuntu/hdd3/cqq/hw/models
export RESULTS_ROOT=/home/ubuntu/hdd3/cqq/hw/0814/results
export INPUT_VIDEO=/home/ubuntu/hdd3/cqq/hw/funz_test.mp4
export LR_ASD_PYTHON="$(command -v python)"
```

`MODEL_ROOT` 按实际路径改；下面所有命令都假定这四个变量已导出。

### 权重

```bash
# Real-ESRGAN（约 1 MB）
mkdir -p "$MODEL_ROOT/RealESRGAN"
curl --fail --location \
  https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesr-general-x4v3.pth \
  -o "$MODEL_ROOT/RealESRGAN/realesr-general-x4v3.pth"

# KEEP
mkdir -p "$MODEL_ROOT/KEEP"
curl --fail --location \
  https://github.com/jnjaby/KEEP/releases/download/v1.0.0/KEEP-b76feb75.pth \
  -o "$MODEL_ROOT/KEEP/KEEP-b76feb75.pth"
ls -l "$MODEL_ROOT/RealESRGAN" "$MODEL_ROOT/KEEP"
```

### 依赖

```bash
pip install realesrgan basicsr          # 臂 2

git clone --recursive https://github.com/jnjaby/KEEP "$REPO_ROOT/third_party/KEEP"
cd "$REPO_ROOT/third_party/KEEP" && pip install -r requirements.txt && python setup.py develop
export KEEP_REPO="$REPO_ROOT/third_party/KEEP"
```

> `basicsr` 在新版 torchvision 上会报 `functional_tensor` 缺失。若命中，改导入即可：
> `sed -i 's/torchvision.transforms.functional_tensor/torchvision.transforms.functional/' $(python -c "import basicsr,os;print(os.path.dirname(basicsr.__file__))")/data/degradations.py`

## 运行

各臂只改前几行环境变量，其余参数与 baseline 一致。结果目录必须不存在。

### 臂 1 — Lanczos + 无损

```bash
cd "$REPO_ROOT/works/funz_test/experiments/funz_test_person_asd_pipeline"

LR_ASD_PYTHON="$LR_ASD_PYTHON" \
LR_ASD_PROJECT="$REPO_ROOT/works/LR-ASD-facedet" \
FACE_DETECTOR=retinaface FACE_DET_MODEL_ROOT="$MODEL_ROOT/RetinaFace" \
FACE_DET_CONF=0.5 FACEDET_SCALE=1.0 \
CROP_SR=lanczos CROP_LOSSLESS=1 \
LR_ASD_WEIGHT="$MODEL_ROOT/LR-ASD/pretrain_AVA.model" \
YOLO_WEIGHT="$MODEL_ROOT/YOLO11/yolo11n.pt" YOLO_DEVICE=0 \
CUDA_VISIBLE_DEVICES=0 \
  bash run_pipeline.sh "$INPUT_VIDEO" "$RESULTS_ROOT/crop_sr_arm1_lanczos"
```

### 臂 2 — Real-ESRGAN + 无损

```bash
cd "$REPO_ROOT/works/funz_test/experiments/funz_test_person_asd_pipeline"

LR_ASD_PYTHON="$LR_ASD_PYTHON" \
LR_ASD_PROJECT="$REPO_ROOT/works/LR-ASD-facedet" \
FACE_DETECTOR=retinaface FACE_DET_MODEL_ROOT="$MODEL_ROOT/RetinaFace" \
FACE_DET_CONF=0.5 FACEDET_SCALE=1.0 \
CROP_SR=realesrgan CROP_SR_MODEL_ROOT="$MODEL_ROOT/RealESRGAN" CROP_LOSSLESS=1 \
LR_ASD_WEIGHT="$MODEL_ROOT/LR-ASD/pretrain_AVA.model" \
YOLO_WEIGHT="$MODEL_ROOT/YOLO11/yolo11n.pt" YOLO_DEVICE=0 \
CUDA_VISIBLE_DEVICES=1 \
  bash run_pipeline.sh "$INPUT_VIDEO" "$RESULTS_ROOT/crop_sr_arm2_realesrgan"
```

### 臂 3 — KEEP + 无损

先冒烟测试，确认权重与架构 kwargs 匹配（**不要跳过**，否则可能白跑一小时）：

```bash
cd "$REPO_ROOT/works/LR-ASD-facedet"
KEEP_REPO="$REPO_ROOT/third_party/KEEP" CUDA_VISIBLE_DEVICES=2 python - <<'PY'
import numpy as np
from model.cropEnhancer.keep import KeepSR
import os
enh = KeepSR(modelRoot=os.path.join(os.environ['MODEL_ROOT'], 'KEEP'))
out = list(enh.process([np.random.randint(0, 255, (150, 150, 3), dtype=np.uint8) for _ in range(8)]))
print('frames', len(out), 'shape', out[0].shape, '|', enh.summary())
PY
```

期望输出 `frames 8 shape (224, 224, 3)`。若在 `load_state_dict` 报错，把 `KEEP_REPO/inference_keep.py` 里的架构 kwargs 抄成 JSON，用 `CROP_KEEP_ARCH` 传入。

```bash
cd "$REPO_ROOT/works/funz_test/experiments/funz_test_person_asd_pipeline"

LR_ASD_PYTHON="$LR_ASD_PYTHON" \
LR_ASD_PROJECT="$REPO_ROOT/works/LR-ASD-facedet" \
FACE_DETECTOR=retinaface FACE_DET_MODEL_ROOT="$MODEL_ROOT/RetinaFace" \
FACE_DET_CONF=0.5 FACEDET_SCALE=1.0 \
CROP_SR=keep CROP_SR_MODEL_ROOT="$MODEL_ROOT/KEEP" CROP_LOSSLESS=1 \
KEEP_REPO="$REPO_ROOT/third_party/KEEP" \
LR_ASD_WEIGHT="$MODEL_ROOT/LR-ASD/pretrain_AVA.model" \
YOLO_WEIGHT="$MODEL_ROOT/YOLO11/yolo11n.pt" YOLO_DEVICE=0 \
CUDA_VISIBLE_DEVICES=2 \
  bash run_pipeline.sh "$INPUT_VIDEO" "$RESULTS_ROOT/crop_sr_arm3_keep"
```

## 每个臂跑完都要看

```bash
ARM=crop_sr_arm2_realesrgan   # 改成对应臂

grep "Crop enhancer" "$RESULTS_ROOT/$ARM/lr_asd/inference.log"
```

`skipped` 应为 0。**非 0 意味着该臂在那些帧上静默退回了 baseline**——尤其要留意暗轨（tracks 2/3/4），那正是本实验的目标区域，在那里退化成 baseline 会让结果失去意义。

## 对比

```bash
cd "$REPO_ROOT/works/LR-ASD-facedet"
ARM=crop_sr_arm2_realesrgan

OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
python experiments/asd_frame_diff/compare_asd_frame_sets.py \
  --baseline "$RESULTS_ROOT/pipeline_retinaface/person_asd_results" \
  --variant  "$RESULTS_ROOT/$ARM/person_asd_results" \
  --baseline-name pipeline_retinaface --variant-name "$ARM" \
  --output-dir "$RESULTS_ROOT/crop_sr_diff/${ARM}_vs_baseline"
```

因为各臂的检测阶段与 baseline 完全相同，`variant_only` 与 `baseline_only` 应为空，全部帧落在 `shared`——**若非如此，说明几何或检测被意外改动了**。这是一次免费的健全性检查，代替了不再单跑的零回归臂。

结论看 `shared_frame_flip_segments.tsv`，其 `start_s` 即人工核验取点。鉴于 ASD 输出本身不准，**人工核验为主要判据**，`logit_distribution.tsv` 之类仅供参考。

## Notes

1. baseline 用既有 `pipeline_retinaface`，不重跑。其代码版本早于本次改动，但默认路径（`--cropSR none`）保留了上游原有的 `cv2.resize(face, (224, 224))` 调用，未做等价改写。
2. 臂 1 把「换插值核」与「无损写出」合并，无法区分两者贡献。若臂 1 有效且需拆分，再单跑 `CROP_SR=none CROP_LOSSLESS=1`。
3. `CROP_SR_MIN_UPF` 默认 0（永不跳过）。按倍率过滤是把 SR 当放大器；在 0.073 bit/pixel 下大脸同样有压缩伪影，且 occupant_1/occupant_3 贡献了 16–20% 的正 logit。
4. FFV1 若写不出，`Columbia_test.py` 里把 `'FFV1'` 换成 `'HFYU'`。ASD 只读亮度通道，两者的亮度都无损。
5. KEEP 会缓存整条轨迹（时序传播的前提）。最长轨迹 4542 帧、裁剪约 150 px，约几百 MB。
