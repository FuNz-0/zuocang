# degradation_profile

量化 `funz_test.mp4` 在 LR-ASD pipeline 中的画质退化，为后续超分/降噪选型提供实测参数。

**只读**：只读取已有 pipeline 结果目录（`pyframes` / `pywork/tracks.pckl` / `pycrop`）与源视频，不写回任何 pipeline 结果。

## 结论摘要

在 `pipeline_retinaface`（4543 帧 @25fps，8 条脸轨迹，13512 人脸帧）上实测：

- **退化以「欠曝 + 上采样」为主，噪声不是问题**。
- 需要修复的是 occupant_2 的前 107 秒（tracks 2/3/4，2685 帧，占全部人脸帧 19.9%）。
- occupant_1 / occupant_3 的人脸框已达 117–127 px，`crop_video` 对其几乎不放大（倍率 1.0），**超分对这两人无效**。

## 实测退化画像

源视频：960×544，H.264 High，1.15 Mbps，30 fps，yuv420p，tv range。

逐轨迹（`s` 为 `proc_track` 半框尺寸，上采样倍率 = 224 / (2.8·s)）：

| track | occupant | 脸框 px | 上采样倍率 | 亮度 | 灰阶数 | ASD 输入 lap_var | noise σ |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | occupant_1 | 118 | 1.04 | 64 | — | 24.2 | 0.385 |
| 6 | occupant_1 | 117 | 1.07 | 80 | — | 24.1 | 0.412 |
| 1 | occupant_3 | 127 | 1.00 | 69 | 155 | 80.9 | 0.498 |
| **2** | **occupant_2** | **53** | **2.21** | **23** | **34** | **2.7** | 0.134 |
| **3** | **occupant_2** | **51** | **2.33** | **14** | — | **1.4** | 0.065 |
| **4** | **occupant_2** | **52** | **2.19** | **16** | **26** | **1.8** | 0.092 |
| 5 | occupant_2 | 68 | 1.72 | 82 | — | 41.2 | 0.371 |
| 7 | occupant_2 | 77 | 1.62 | 68 | 158 | 28.6 | 0.391 |

- **ASD 输入 lap_var** = 送入视觉分支的 112×112 中心裁剪的 Laplacian 方差。暗轨 1.4–2.7，亮轨 24–81，**相差 15–45 倍**。
- **灰阶数** = 人脸框内实际存活的不同亮度值个数。暗轨 26–34 级，亮轨 155–158 级。
- **noise σ** = Immerkaer 估计。暗轨反而**低于**亮轨——暗部是被编码器量化压平，不是被噪声淹没。**降噪在此只会抹掉仅存细节。**

`crop_video` 的上采样倍率由 `--cropScale 0.40` 决定：裁剪边长 = 2.8·s，再 resize 到 224。全部人脸帧中 80.4% 处于放大状态（倍率 > 1）。

### 暗部细节是源头丢失，非 pipeline 造成

把源 mp4 无损解码出同一帧同一框，与 `pyframes` 的 JPEG 逐项对比（`phase0_shadow.py`）：

| | pyframes | 源 mp4 |
| --- | ---: | ---: |
| track 2 灰阶数 | 34 | 34 |
| track 4 灰阶数 | 26 | 26 |
| track 4 亮度 | 16.7 | 15.9 |

灰阶数完全一致 → **欠曝在拍摄/编码时已发生，改 pipeline 预处理救不回来**。

pipeline 自身的二次编码（mpeg4 + JPEG）确实有损失：亮轨上源视频的 `detail_gamma` 比 pyframes 高 17–26（约 10–25% 高频能量）。这部分可通过改用无损中间格式免费拿回，但与 occupant_2 的欠曝问题无关。

## 对超分/降噪选型的含义

| 方向 | 判断 | 依据 |
| --- | --- | --- |
| 低照度增强 | **优先** | 暗轨灰阶仅剩 26–34 级 |
| 超分 | 仅对 occupant_2 有意义 | 其余两人倍率已为 1.0 |
| 降噪 | **不建议** | 暗轨 σ=0.065–0.13，低于亮轨 |
| 无损中间格式 | 顺带可做 | 免费拿回 10–25% 高频 |

生成式人脸修复（GFPGAN / CodeFormer / GPEN）会幻觉嘴部细节，而 ASD 视觉分支读的正是唇动，且逐帧处理破坏时序一致性——建议作为**风险对照组**而非默认方案。

## 结构

- `phase0_degradation.py` — 主度量脚本，产出 JSON 退化画像（A 人脸尺寸/上采样倍率、B 帧质量、B2 人脸块质量、C ASD 实际输入）。
- `phase0_shadow.py` — 对比 `pyframes` 与源 mp4 的同框暗部细节，判定退化发生在哪一环。

## 用法

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
python experiments/degradation_profile/phase0_degradation.py \
  "$RESULTS_ROOT/funz_test/pipeline_retinaface" \
  --stride 20 --json "$RESULTS_ROOT/LR-ASD-facedet/degradation_profile/retinaface.json"

OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
python experiments/degradation_profile/phase0_shadow.py \
  "$RESULTS_ROOT/funz_test/pipeline_retinaface" "$INPUT_VIDEO" \
  --tracks 2,4,7,1 --n 14
```

`phase0_degradation.py` 接受 pipeline 根目录（自动进 `lr_asd/`）或直接接 LR-ASD 输出目录。

## 参数

| 参数 | 默认 | 说明 |
| --- | --- | --- |
| `--stride` | `20` | 帧采样间隔。4543 帧 → 228 个采样点 |
| `--json` | 空 | 另存 JSON；留空只打印 |
| `--tracks` | `2,4` | `phase0_shadow.py` 要对比的轨迹号 |
| `--n` | `16` | 每条轨迹的采样帧数 |
| `--fps` | `25.0` | pipeline 帧率，用于把帧号换算成源视频时间戳 |

`phase0_shadow.py` 每个采样点调一次 `ffmpeg -ss` 精确寻址，较慢；`--n` 不宜设大。

## Notes

1. 表中 `occupant` 归属来自 `asd_track_attachment/face_track_to_person_trajectory.tsv`，非本脚本产出。
2. lap_var 随局部对比度缩放，暗部数值天然偏低；脚本同时输出对比度归一化的 `lap_var_norm`，跨明暗比较应看后者。表中列原始值是为了体现视觉分支实际收到的绝对高频能量。
3. **本画像只描述退化，不证明退化限制了 ASD 精度。** funz_test 无标注，且 ASD 输出经人工核验本身即不够准确，故不能用其输出反推画质影响。因果结论需带标注基准（`Columbia_test.py` 的 `evaluate_col_ASD()`）。
4. 单视频、单场景、3 人固定中控台视角。换车型或光照，退化画像需重测。
