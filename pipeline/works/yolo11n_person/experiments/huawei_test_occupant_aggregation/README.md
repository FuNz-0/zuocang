# lxf Test 乘员聚合

此实验从 YOLO11n 的 COCO `person` 检测生成短人物轨迹，并为后续的车内乘员数量估计和轨迹聚合保存时空与外观特征。它不使用跨视频固定像素座位区域，也不运行人脸识别。

## 第一阶段：短轨迹

使用 ByteTrack 关联相邻视频帧中的 YOLO 人物框。`track_buffer=90`（3 秒）允许短暂检测缺失后恢复同一跟踪 ID。每条短轨迹保存：

- 相对中心位置、框尺度、时间范围和检测置信度；
- 从人物框裁剪得到的 HSV 颜色直方图，用作轻量人体外观特征；
- 每帧带跟踪 ID 的人物框。

这些特征只用于同一视频内的片段关联，不构成跨视频身份识别。

## 输入和参数

- 输入：`works/lxf_test/media/lxf_test.mp4`
- 权重：`models/YOLO11/yolo11n.pt`
- 类别：COCO `person`（ID 0）
- 检测阈值：`0.15`
- 推理尺寸：`640`
- 跟踪器：ByteTrack，`track_buffer=90`

## 输出

外部结果目录为 `/all/yiran03-disk1/public_home/xiongyuxiang/tmp2/results/yolo11n_person/lxf_test_occupant_aggregation/`：

- `tracked_persons.mp4`：带输入音频、人物框与跟踪 ID 的视频。
- `person_track_detections.tsv`：逐帧人物检测及短轨迹 ID。
- `tracklets.tsv`：每条短轨迹的时间、相对几何和置信度概况。
- `tracklet_features.npz`：短轨迹的轻量外观特征和几何特征。
- `tracking_summary.md`：短轨迹覆盖统计。

## 运行

在项目根目录先运行短轨迹，再对同一输出目录聚合：

```bash
bash experiments/lxf_test_occupant_aggregation/run_tracking.sh
bash experiments/lxf_test_occupant_aggregation/run_aggregation.sh
```

两个包装器默认使用本文档列出的输入、权重和结果路径；它们会限制 BLAS 线程、清除 HTTP(S) 代理并拒绝覆盖已有输出。第二阶段以视频时长三分之一作为长稳定锚点阈值。锚点以归一化人物框中心和尺寸自动合并；非锚点短轨迹按相对几何与 HSV 外观特征归属，低质量或不确定片段保留为 `noise` 或 `review`。

本视频已得到 `K=3`：两类前景/前排候选和一类后景/后排候选。`face_track_to_occupant.tsv` 还将 LR-ASD 的 22 条人脸轨迹按时间和人脸中心落入人物框的关系投票关联到这些视频内乘员类。
