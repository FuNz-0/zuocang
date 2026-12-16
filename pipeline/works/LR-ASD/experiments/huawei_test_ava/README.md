# funz Test AVA 推理（可选检测器）

此实验以 funz Test 的标准化 MP4 为输入，使用 LR-ASD 的 `pretrain_AVA.model` 完成端到端人脸检测、轨迹关联、ASD 打分和可视化。与 `works/LR-ASD` 的同名实验相比，唯一区别是**人脸检测器可选**。

## 输入与模型

- 输入：一个带音频的 `.mp4` 或 `.avi`；funz Test 默认使用 `$INPUT_VIDEO`。
- ASD 模型：`$MODEL_ROOT/LR-ASD/pretrain_AVA.model`，通过项目根目录的 `weight/` 链接加载。
- 人脸检测器，二选一：
  - `s3fd`（默认）：`$MODEL_ROOT/LR-ASD/sfd_face.pth`，通过 `model/faceDetector/s3fd/sfd_face.pth` 链接加载。
  - `scrfd`：`$MODEL_ROOT/SCRFD/models/buffalo_l/`，需额外安装 `insightface` 与 `onnxruntime-gpu`。
- Conda 环境：`lr-asd`；环境、权重与两个符号链接的建立步骤见项目 [README](../../README.md)。

运行前先按根 README 定义 `REPO_ROOT`、`MODEL_ROOT`、`RESULTS_ROOT`、`INPUT_VIDEO`，并激活环境：

```bash
cd "$REPO_ROOT/works/LR-ASD-facedet"
conda activate lr-asd
export LR_ASD_PYTHON="$(command -v python)"
```

## 运行

三个位置参数依次为 `结果目录`、`输入视频`、`ASD 权重`；结果目录必须不存在。

```bash
LR_ASD_PYTHON="$LR_ASD_PYTHON" FACE_DETECTOR=s3fd \
  bash experiments/funz_test_ava/run_inference.sh \
  "$RESULTS_ROOT/LR-ASD-facedet/funz_test_s3fd" \
  "$INPUT_VIDEO" \
  "$MODEL_ROOT/LR-ASD/pretrain_AVA.model"
```

换检测器只改环境变量，其余参数保持一致，保证是单变量对比：

```bash
LR_ASD_PYTHON="$LR_ASD_PYTHON" \
FACE_DETECTOR=scrfd FACE_DET_MODEL_ROOT="$MODEL_ROOT/SCRFD" \
FACE_DET_CONF=0.5 FACEDET_SCALE=1.0 \
  bash experiments/funz_test_ava/run_inference.sh \
  "$RESULTS_ROOT/LR-ASD-facedet/funz_test_scrfd" \
  "$INPUT_VIDEO" \
  "$MODEL_ROOT/LR-ASD/pretrain_AVA.model"
```

| 环境变量 | 默认 | 说明 |
| --- | --- | --- |
| `FACE_DETECTOR` | `s3fd` | 检测器名称，对应 `--faceDetector` |
| `FACE_DET_MODEL_ROOT` | 空 | insightface 模型根目录，`scrfd` 必填 |
| `FACE_DET_MODEL_NAME` | `buffalo_l` | insightface 模型包名 |
| `FACE_DET_CONF` | `0.9` | 检测置信度阈值；**换 scrfd 必须调低**，见下 |
| `FACEDET_SCALE` | 不传 | 检测缩放系数；不设则用上游默认 0.25 |

> `0.9` 是上游按 S3FD 的分数分布定的。SCRFD 在本视频上的分数区间实测为 0.60–0.87，**一个都过不了 0.9**，不调就是 0 条轨迹。SCRFD 用 `FACE_DET_CONF=0.5`（insightface 默认值）。
| `LR_ASD_FFMPEG_THREADS` | `1` | ffmpeg 线程数 |

不设置任何变量时，执行路径与 `works/LR-ASD` 的同名实验完全等价。

脚本在临时目录中为上游刚性的 `--videoFolder/--videoName` 布局创建输入链接，完成后才把生成的目录原子地移动到指定结果目录。它会清除 HTTP/HTTPS 代理变量，并为 NumPy/BLAS 显式限制单线程。

## 输出

输出保存至传入的结果目录。关键文件为 `pyavi/video_out.avi`、`pywork/tracks.pckl` 与 `pywork/scores.pckl`；后两者供 `works/funz_test` 的人物轨迹归属和按人物导出使用。成功后可选择创建本地链接：

```bash
ln -s "$RESULTS_ROOT/LR-ASD-facedet/funz_test_scrfd" results/funz_test_scrfd
```

## 对比要点

`pywork/tracks.pckl` 的轨迹条数、每条轨迹的帧数分布、覆盖率是检测器好坏最直接的代理指标——同一段视频里 3 名乘员被切成越少的片段、覆盖率越高越好。因为车内只有 3 个人，`faces.pckl` 中「检到 ≥4 张脸的帧数」可直接当作误检下界。

**对比必须固定检测参数。** `FACE_DET_CONF` 与 `FACEDET_SCALE` 都要在两次运行间保持一致，否则比出来的是参数而不是检测器。本实验第一轮就因为 s3fd 跑 0.25/0.9、scrfd 跑 1.0/0.5 而得出过错误结论。

代理指标也不等于 ASD 精度：召回更多侧脸/小脸可能让覆盖率变好而真实精度下降，funz Test 视频没有标注，无法据此下精度结论。
