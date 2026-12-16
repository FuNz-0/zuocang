# lxf Test End-to-End Person-Classified ASD Pipeline

`run_pipeline.sh` is the single reproducible entry point from the normalized source MP4 to two final deliverables:

1. `person_asd_results/`: LR-ASD raw logits grouped by each video-local person trajectory, with a `hard_visual_evidence` flag.
2. `continuous_tracks/`: one state-labelled, frame-continuous person trajectory per inferred occupant.

It runs the official LR-ASD face-track/ASD pipeline, YOLO11n + ByteTrack, video-local occupant aggregation, continuous trajectory reconstruction, face-track attachment, ASD-by-person export, the overlay video renderer, and a final contract validator.

## Run

```bash
bash run_pipeline.sh \
  /home/huteng/xiongyuxiang/tmp2/works/lxf_test/media/lxf_test.mp4 \
  /all/yiran03-disk1/public_home/xiongyuxiang/tmp2/results/lxf_test/lxf_test_person_asd_pipeline
```

The runner refuses to overwrite an existing output directory. It explicitly disables HTTP(S) proxies and limits BLAS thread counts to one. It uses weights already stored under the shared `models/` directory and does not download packages or weights.

## Result Layout

- `lr_asd/`: official LR-ASD intermediate and visual outputs.
- `person_aggregation/`: YOLO11n/ByteTrack detections plus video-local occupant aggregation.
- `continuous_tracks/`: final per-person trajectories and visualization.
- `asd_track_attachment/`: face-to-person associations and the combined person/ASD overlay video.
- `person_asd_results/`: raw ASD logits grouped by person trajectory.
- `pipeline_report.md` and `pipeline_validation.json`: end-to-end output-contract validation.
