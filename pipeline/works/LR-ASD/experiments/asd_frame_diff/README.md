# asd_frame_diff

对比两次 `works/funz_test` 端到端 pipeline 的逐人物 ASD 结果，回答「换检测器多出来的帧到底是什么」。

**只读**：只读取每个 run 的 `person_asd_results/person_asd_scores.tsv`，不写回任何 pipeline 结果目录。

## 结构

- `compare_asd_frame_sets.py` — 差集分析，产出 `report.md` 与 8 个 TSV。

## 用法

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
python experiments/asd_frame_diff/compare_asd_frame_sets.py \
  --baseline "$RESULTS_ROOT/funz_test/pipeline_s3fd_default/person_asd_results" \
  --variant  "$RESULTS_ROOT/funz_test/pipeline_retinaface/person_asd_results" \
  --baseline-name s3fd_default --variant-name retinaface \
  --output-dir "$RESULTS_ROOT/LR-ASD-facedet/asd_frame_diff/retinaface_vs_s3fd_default"
```

以 `(occupant_id, video_frame_index)` 为键，把两个 run 的打分帧分成三组：

| 组 | 含义 |
| --- | --- |
| `variant_only` | 只有 variant 检出并打分的帧——即「多出来的帧」 |
| `shared` | 两边都检出的帧；同帧不同框，可直接比较 logit |
| `baseline_only` | 只有 baseline 有的帧——即 variant 反而丢掉的帧 |

## 输出

| 文件 | 内容 |
| --- | --- |
| `report.md` | 全部结论与判据 |
| `frame_set_counts.tsv` | 逐乘员的三组规模 |
| `logit_distribution.tsv` | 各组 logit 的分位数与正比例 |
| `logit_histogram.tsv` | 新增帧 vs 共有帧的 logit 直方图 |
| `variant_only_segments.tsv` | 新增帧合并成的连续时间段，按长度排序 |
| `shared_frame_delta.tsv` | 共有帧的逐帧配对差、翻转计数 |
| `shared_frame_flips.tsv` | **两边都检出脸但说话判定翻转的逐帧清单** |
| `shared_frame_flip_segments.tsv` | 上者合并成的时间段 |
| `shared_frame_largest_delta.tsv` | 共有帧中绝对差最大的若干帧 |

`variant_only_segments.tsv` 与 `shared_frame_flip_segments.tsv` 的 `start_s` 可直接用于人工核验取点。

## 参数

| 参数 | 默认 | 说明 |
| --- | --- | --- |
| `--gap-tolerance` | `3` | 段合并的最大帧间隔。源视频 30 fps、ASD 25 fps，正常间隔本就是 1–2 帧，不能设 1 |
| `--top-segments` | `20` | report 中展示的段数 / 最大差帧数 |

同一 `(occupant, frame)` 出现多行（两条脸轨迹归属同一人）时取 logit 最大者，重复计数在 `report.md` 抬头报出。
