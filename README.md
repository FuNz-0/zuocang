# 1124_infer_batch 环境准备与启动

`prepare.sh` 负责一次性准备好运行环境：创建虚拟环境、安装 Python 依赖、下载全部模型权重。
准备成功后即可用 `start.sh run` 开始推理。

## 一、运行 prepare.sh

进入项目目录后执行（环境变量按需调整）：

```bash
UV_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple \
HF_ENDPOINT=https://hf-mirror.com \
HF_TOKEN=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 \
bash prepare.sh
```

也可以从上级目录运行 `bash 1124_infer_batch/prepare.sh`，脚本会自行定位自身路径。

> ⚠️ `HF_TOKEN` 是敏感信息，请勿提交到公开仓库或分享给他人；必要时改成从环境变量读取。

## 二、环境变量

| 变量 | 必需 | 说明 |
|---|---|---|
| `UV_INDEX_URL` | 推荐 | uv/pip 的 PyPI 镜像。国内直连 `pypi.org` 会被连接重置，必须用镜像 |
| `HF_ENDPOINT` | 推荐 | HuggingFace 镜像，如 `https://hf-mirror.com`。设为非官方源时脚本会自动禁用 Xet 下载后端（其 CDN `us.aws.cdn.hf.co` 在国内被墙） |
| `HF_TOKEN` | 必需 | HuggingFace token，下载 pyannote 等受限仓库时必需 |
| `PREPARE_DOWNLOAD_TIMEOUT` | 可选 | 单个下载地址的读超时秒数，默认 `30`。来源普遍不可达时可调小，以便尽快进入手动下载提示 |
| `VENV_DIR` | 可选 | 虚拟环境目录，默认 `1124_infer_batch/.venv` |
| `PYTHON_BIN` | 可选 | 使用的 Python 可执行文件，默认 `$VENV_DIR/bin/python` |

## 三、命令行选项

```
--skip-python       不安装 Python 包，只下载/校验权重
--skip-weights      不下载权重，只安装依赖/校验
--force-download    即使目标文件已存在也重新下载（用于补全中途失败的快照）
--hf-token TOKEN    HuggingFace token（等同于设置 HF_TOKEN）
--no-validate       跳过最后的 import 与模型路径校验
-h, --help          查看帮助
```

## 四、下载的模型权重

全部落在 `models/` 下：

| 路径 | 来源 |
|---|---|
| `models/Qwen3-ASR-1.7B` | HuggingFace 快照 |
| `models/Qwen3-ForcedAligner-0.6B` | HuggingFace 快照 |
| `models/speaker-diarization-community-1` | HuggingFace 快照（受限仓库，需 `HF_TOKEN`） |
| `models/LR-ASD/pretrain_AVA.model` | GitHub（经 gh-proxy 回退） |
| `models/LR-ASD/sfd_face.pth` | 多源回退（HF / adrianbulat.com） |
| `models/YOLO11/yolo11n.pt` | GitHub（经 gh-proxy 回退） |

## 五、网络不通时：手动下载回退

如果某个权重自动下载超时或失败，脚本不会无限重试，而是打印中文提示并退出，内容包含：

- 需要的文件名 / 仓库名
- **目标绝对路径**（把文件放到这里）
- 建议的来源 URL（浏览器打开，必要时挂 VPN）
- 文件最小尺寸要求

把文件手动下载并放到指定路径后，重新运行 `bash prepare.sh` 即可——已下载完成的文件会自动跳过，从断点继续。

示例（`sfd_face.pth` 自动下载失败时）：

```
[prepare][需要手动下载] S3FD face detector weight
  自动下载失败，已尝试 3 个地址。
  请手动下载该文件，并放到以下路径:
    /.../1124_infer_batch/models/LR-ASD/sfd_face.pth
  建议来源（用浏览器打开任一，或挂 VPN）:
    - https://gh-proxy.com/https://huggingface.co/irishavmishra/s3fd-face-detector/resolve/main/sfd_face.pth
    - https://www.adrianbulat.com/downloads/python-face-alignment/model/s3fd.pth
  文件最小要求: 80000000 字节。
  放好文件后重新运行:  bash prepare.sh
  （已下载完成的文件会自动跳过，无需重来。）
```

## 六、prepare 成功后

```bash
bash start.sh run            # 部署模型并跑默认样例视频
bash start.sh check          # 仅检查环境/包/CUDA，不加载模型
bash start.sh run --dry-run  # 只打印命令，不真正启动
```

`start.sh` 的完整选项见 `bash start.sh -h`。
# zuocang
# zuocang
# zuocang
# zuocang
