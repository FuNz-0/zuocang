# ASD基于人脸超分优化

在 `crop_video` 的裁剪与 resize 之间插入超分，比较其对 ASD 输出的影响。

**几何不变**：增强器只改像素，`bs` / `cropScale` 不动。各配置喂给 ASD 的取景与 baseline 完全一致。

## 输入状态

超分作用在 `crop_video` 切出的人脸裁剪上，而三名乘员的裁剪差异很大。先量化这一差异，后续结果按乘员分列即基于此。

源视频 960×544 / H.264 / 1.15 Mbps ≈ **0.073 bit/pixel** / 30 fps。`.qt → .mp4` 为 `-c copy` 流拷贝，比特流未变。

逐轨迹：

| track | occupant | 脸框 px | upf | lap_var |
| ---: | --- | ---: | ---: | ---: |
| 0 | occupant_1 | 118 | 1.04 | 24.2 |
| 6 | occupant_1 | 117 | 1.07 | 24.1 |
| 1 | occupant_3 | 127 | 1.00 | 80.9 |
| **2** | **occupant_2** | **53** | **2.21** | **2.7** |
| **3** | **occupant_2** | **51** | **2.33** | **1.4** |
| **4** | **occupant_2** | **52** | **2.19** | **1.8** |
| 5 | occupant_2 | 68 | 1.72 | 41.2 |
| 7 | occupant_2 | 77 | 1.62 | 28.6 |

- **脸框 px** — 检测框边长，即超分前的原生人脸尺寸。
- **upf** — 上采样倍率，`224 ÷ 2.8·s`。`crop_video` 把裁剪缩放到 224 时的放大倍数，>1 即被放大。
- **lap_var** — ASD 实际读取的 112×112 中心区的 Laplacian 方差，衡量裁剪中可供恢复的高频含量。

两组轨迹相差很远：

| | 脸框 | upf | lap_var |
| --- | ---: | ---: | ---: |
| tracks 0/1/5/6/7 | 68–127 px | 1.00–1.72 | 24–81 |
| occupant_2 tracks 2/3/4（2685 帧，占 19.9%） | 51–53 px | 2.19–2.33 | 1.4–2.7 |

即前者几乎不需要放大、高频尚存，后者放大逾两倍而高频含量低一个数量级。

实验中 `CROP_SR_MIN_UPF` 取 0，即不按倍率跳过任何帧，两组轨迹都参与处理。

## 对比方法

| 方法 | 类型 | 说明 |
| --- | --- | --- |
| Lanczos | 插值核 | 不加载模型，仅把 `cv2.resize` 的插值方式换成 `INTER_LANCZOS4` |
| [Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN)（2021） | 盲图像超分 | 逐帧处理，对抗训练。用 `realesr-general-x4v3`（SRVGGNetCompact，约 1 MB） |
| [RealViformer](https://github.com/Yuehan717/RealViformer)（ECCV 2024） | 真实世界视频超分 | 通道注意力 + 时序传播，基于 BasicVSR / Restormer。**无人脸先验** |
| [KEEP](https://github.com/jnjaby/KEEP)（ECCV 2024） | 视频人脸超分 | Kalman 式特征传播跨帧维持人脸先验；基于 CodeFormer 框架，**含人脸生成码本** |


## 实验结果

五个配置，检测阶段完全相同（RetinaFace 1.0/0.5），仅裁剪后的像素处理不同。除 baseline 外均启用 `CROP_LOSSLESS=1`，故 Lanczos 一行含「换插值核」与「无损写出」两个改动，二者贡献未拆分。

### 输出：判为说话的帧占比

正 logit 比例 = ASD logit > 0 的帧占该乘员打分帧的比例。括号内为相对 baseline 的变化（百分点）。打分帧数：occupant_1 4513、occupant_2 4450、occupant_3 4521，合计 13484。

| 配置 | 时序 | 人脸先验 | 总体 | occupant_1 | occupant_2 | occupant_3 |
| --- | :-: | :-: | ---: | ---: | ---: | ---: |
| baseline（双线性） | — | — | 14.14% | 19.52% | 5.89% | 16.88% |
| Lanczos | ✗ | ✗ | 13.53% (−0.61) | 18.97% (−0.55) | 6.16% (+0.27) | 15.35% (−1.53) |
| Real-ESRGAN | ✗ | ✗ | 13.06% (−1.08) | 20.76% (+1.24) | **3.33% (−2.56)** | 14.95% (−1.93) |
| RealViformer | **✓** | ✗ | 13.53% (−0.61) | 20.92% (+1.40) | 5.55% (−0.34) | 14.00% (−2.88) |
| **KEEP** | ✓ | **✓** | **18.44% (+4.30)** | 21.63% (+2.11) | **13.48% (+7.59)** | 20.13% (+3.25) |

「时序」指模型是否跨帧传播，「人脸先验」指是否带人脸生成码本，取值见[对比方法](#对比方法)。

### 改动量：与 baseline 的逐帧配对比较

| 配置 | mean_delta | mean_abs_delta | identical | 翻转 正/负 |
| --- | ---: | ---: | ---: | ---: |
| Lanczos | −0.023 | 0.143 | 27.8% | 50 / 132 |
| Real-ESRGAN | −0.023 | 0.235 | 15.7% | 136 / 281 |
| RealViformer | −0.068 | 0.248 | 17.1% | 156 / 238 |
| **KEEP** | **+0.556** | **0.643** | **5.6%** | **710 / 130** |

`identical` 为逐帧 logit 与 baseline 完全相同的比例，越低表示改动越广；「翻转」为正负号发生变化的帧数（负转正 / 正转负）。

**耗时**（单次测量、共享机器，仅作数量级参考）

| 配置 | 裁剪阶段 | ASD 打分阶段 |
| --- | ---: | ---: |
| baseline | 65 s | 14 s |
| Lanczos | 109 s | 44 s |
| Real-ESRGAN | 426 s | 59 s |
| RealViformer | 1015 s | 65 s |
| KEEP | 2430 s | 59 s |

四个处理配置的 `variant_only` 与 `baseline_only` 均为 0，13484 帧全部落在 `shared`，即检测与取景未被改变。

## 结果分析

**1. 时序与人脸先验的对照。** RealViformer 与 KEEP 均为视频模型并做时序传播，二者差别在于 KEEP 带人脸生成码本。occupant_2 上 RealViformer 为 −0.34pp、KEEP 为 +7.59pp。不含人脸先验的三个方法总体正例率落在 13.06–13.53%，均低于 baseline 的 14.14%；KEEP 为 18.44%。

**2. KEEP 的改动幅度与分布。** `identical` 为 5.6%、`mean_abs_delta` 为 0.643，均为四者中改动最大者。逐乘员增幅 occupant_1 +2.11pp、occupant_2 +7.59pp、occupant_3 +3.25pp，最大值出现在 occupant_2——即 lap_var 最低、upf 最高的那组轨迹。人工核验记录到该方法在低质量人脸上生成了与实际不符的人脸细节。

**3. 不含人脸先验的三个方法逐乘员方向不一致。** occupant_1（upf 1.04–1.07）为 −0.55 ~ +1.40pp，occupant_3（upf 1.00）为 −1.53 ~ −2.88pp，occupant_2（upf 1.62–2.33）为 −2.56 ~ +0.27pp。三者的总体值落在 13.06–13.53%，均低于 baseline 的 14.14%。

## Notes

1. **正例率变化不指示准确性方向。** ASD 输出经人工核验本身不够准确；若原有误报被消除，正例率同样下降。
2. **funz_test 无标注**，精度结论需另立基准。
3. **baseline 采用既有 `pipeline_retinaface` 结果**。
4. **单视频、单场景**、3 人固定中控台视角、181 秒。换车型、光照或人数，结论未必保持。


## 环境配置

复用 `lr-asd` 环境（按 [LR-ASD README](../LR-ASD/README.md#环境配置) 配置）：

```bash
source /path/to/miniconda3/etc/profile.d/conda.sh
conda activate lr-asd
export LR_ASD_PYTHON="$(command -v python)"
```

实测环境：cv2 4.9.0 / numpy 1.26.1 / torch 2.1.0+cu118，4× TITAN RTX 24 GB（sm 7.5，**无原生 bf16**）。

各增强器按需安装，都是惰性导入，缺哪个都不影响其他配置：

| 配置 | 需要安装 |
| --- | --- |
| `lanczos` | 无 |
| `realesrgan` | `pip install realesrgan basicsr` |
| `keep` | KEEP 仓库（含子模块） |
| `realviformer` | RealViformer 仓库 |

```bash
# KEEP
git clone --recursive https://github.com/jnjaby/KEEP "$REPO_ROOT/third_party/KEEP"

# RealViformer
git clone https://github.com/Yuehan717/RealViformer "$REPO_ROOT/third_party/RealViformer"
pip install -r "$REPO_ROOT/third_party/RealViformer/requirements.txt"
```

## 模型权重

权重一律放 `$MODEL_ROOT` 的模型目录。

```bash
# Real-ESRGAN
mkdir -p "$MODEL_ROOT/RealESRGAN"
curl --fail --location \
  https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesr-general-x4v3.pth \
  -o "$MODEL_ROOT/RealESRGAN/realesr-general-x4v3.pth"

# KEEP
mkdir -p "$MODEL_ROOT/KEEP"
curl --fail --location \
  https://github.com/jnjaby/KEEP/releases/download/v1.0.0/KEEP-b76feb75.pth \
  -o "$MODEL_ROOT/KEEP/KEEP-b76feb75.pth"

# RealViformer
mkdir -p "$MODEL_ROOT/RealViformer"
pip install gdown && gdown --folder \
  https://drive.google.com/drive/folders/1UzDfFSy5oELl7Z-umF_QhMQhUbUU378y \
  -O "$MODEL_ROOT/RealViformer"
```

`realesr-general-x4v3` 为 SRVGGNetCompact，`RealESRGAN_x4plus` / `RealESRNet_x4plus` 为 RRDBNet，`sr.py` 按权重名分派架构。

## 运行示例

| 环境变量 | 默认 | 说明 |
| --- | --- | --- |
| `CROP_SR` | `none` | `none` / `lanczos` / `realesrgan` / `keep` / `realviformer` |
| `CROP_SR_MODEL_ROOT` | 空 | 权重目录，除 `lanczos` 外必填 |
| `CROP_SR_MODEL_NAME` | 空 | 留空则各增强器用自己的默认权重名 |
| `CROP_SR_MIN_UPF` | `0.0` | 上采样倍率低于此值跳过增强；**0 表示永不跳过** |
| `CROP_LOSSLESS` | `0` | 1 则 pycrop 用 FFV1 写出，避免 SR 结果被 XVID 二次量化 |
| `CROP_SR_HALF` | `0` | Real-ESRGAN 用 fp16 |
| `KEEP_REPO` | 空 | KEEP 仓库根目录，`keep` 必填 |
| `CROP_KEEP_ALIGN` | `aligned` | `aligned` / `detect` |
| `CROP_KEEP_CHUNK` / `CROP_KEEP_OVERLAP` | `20` / `4` | KEEP 分块与重叠帧数 |
| `CROP_KEEP_ARCH` | 空 | 覆盖架构 kwargs 的 JSON 路径 |
| `REALVIFORMER_REPO` | 空 | RealViformer 仓库根目录，`realviformer` 必填 |
| `CROP_RVF_CHUNK` / `CROP_RVF_OVERLAP` | `32` / `4` | RealViformer 分块与重叠帧数 |

不设 `CROP_SR` 时，执行路径与上游完全等价。

### 准备

```bash
export REPO_ROOT=/path/to/repo
export MODEL_ROOT=/path/to/models
export RESULTS_ROOT=/path/to/results
export INPUT_VIDEO=/path/to/mp4
```

### 端到端 pipeline

`works/funz_test` 的 `run_pipeline.sh` 直接调用本项目的 `run_inference.sh`，环境变量直通，**无需改动**其余 6 个 stage。

```bash
cd "$REPO_ROOT/works/funz_test/experiments/funz_test_person_asd_pipeline"

LR_ASD_PYTHON="$LR_ASD_PYTHON" \
LR_ASD_PROJECT="$REPO_ROOT/works/LR-ASD-facedet" \
FACE_DETECTOR=retinaface FACE_DET_MODEL_ROOT="$MODEL_ROOT/RetinaFace" \
FACE_DET_CONF=0.5 FACEDET_SCALE=1.0 \
CROP_SR=realesrgan CROP_SR_MODEL_ROOT="$MODEL_ROOT/RealESRGAN" CROP_LOSSLESS=1 \
LR_ASD_WEIGHT="$MODEL_ROOT/LR-ASD/pretrain_AVA.model" \
YOLO_WEIGHT="$MODEL_ROOT/YOLO11/yolo11n.pt" YOLO_DEVICE=0 \
CUDA_VISIBLE_DEVICES=0 \
  bash run_pipeline.sh "$INPUT_VIDEO" "$RESULTS_ROOT/funz_test/crop_sr_arm2_realesrgan"
```

换配置只改前几行，其余参数保持一致：

```bash
CROP_SR=lanczos      CROP_LOSSLESS=1
CROP_SR=realesrgan   CROP_SR_MODEL_ROOT="$MODEL_ROOT/RealESRGAN"   CROP_LOSSLESS=1
CROP_SR=keep         CROP_SR_MODEL_ROOT="$MODEL_ROOT/KEEP"         CROP_LOSSLESS=1 KEEP_REPO="$REPO_ROOT/third_party/KEEP"
CROP_SR=realviformer CROP_SR_MODEL_ROOT="$MODEL_ROOT/RealViformer" CROP_LOSSLESS=1 REALVIFORMER_REPO="$REPO_ROOT/third_party/RealViformer"
```

`CUDA_VISIBLE_DEVICES` 加在变量前缀里即可；换物理卡时 `YOLO_DEVICE` 保持 `0`，它是可见集合内的序号。

跑完检查增强是否覆盖全部帧，`skipped` 应为 0：

```bash
RUN=crop_sr_arm2_realesrgan
grep "Crop enhancer" "$RESULTS_ROOT/funz_test/$RUN/lr_asd/inference.log"
```

### 差集对比

```bash
cd "$REPO_ROOT/works/LR-ASD-facedet"
RUN=crop_sr_arm2_realesrgan

OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
python experiments/asd_frame_diff/compare_asd_frame_sets.py \
  --baseline "$RESULTS_ROOT/funz_test/pipeline_retinaface/person_asd_results" \
  --variant  "$RESULTS_ROOT/funz_test/$RUN/person_asd_results" \
  --baseline-name baseline --variant-name "$RUN" \
  --output-dir "$RESULTS_ROOT/funz_test/crop_sr_diff/${RUN}_vs_baseline"
```

各配置的检测阶段与 baseline 相同，故 `variant_only` 与 `baseline_only` 应为空、全部帧落在 `shared`。非如此即说明几何或检测被改动。

### 可视化对比

`visualize_flips.py` 把判定翻转的段可视化。

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
python experiments/crop_sr/visualize_flips.py \
  --diff-dir     "$RESULTS_ROOT/funz_test/crop_sr_diff/${RUN}_vs_baseline" \
  --baseline-run "$RESULTS_ROOT/funz_test/pipeline_retinaface" \
  --variant-run  "$RESULTS_ROOT/funz_test/$RUN" \
  --output-dir   "$RESULTS_ROOT/funz_test/crop_sr_review/$RUN" \
  --baseline-name baseline --variant-name realesrgan \
  --min-duration 3.0 --top-n 12
```

暗段轨迹可加 `--occupant occupant_2 --gamma 2.2` 单独导出，`--gamma` 只影响显示，不改数值。

| 输出 | 内容 |
| --- | --- |
| `seg*.mp4` | 左 baseline 右处理后的人脸并排，翻转帧标琥珀框 |
| `context_review.mp4` | 各段首尾相连的全景 + 音频，用于判断说话与否 |
| `contact_sheet.jpg` | 总览 |
| `index.md` | 段清单，含时间、翻转帧数、峰值差 |

`context_review.mp4` 的小图默认取 baseline 而非处理后画面，避免用处理结果本身作为判断该处理是否正确的依据。可用 `--inset variant|both` 改。

## 结构

| 路径 | 内容 |
| --- | --- |
| `model/cropEnhancer/` | 增强器实现，惰性导入 |
| `experiments/crop_sr/visualize_flips.py` | 翻转段并排视频 + 全景核验视频 |
| `experiments/degradation_profile/` | 退化画像的度量脚本（只读） |
| `experiments/asd_frame_diff/` | 逐帧差集分析（只读） |
