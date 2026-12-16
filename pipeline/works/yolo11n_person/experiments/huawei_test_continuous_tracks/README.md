# lxf Test Continuous Person Tracks

This experiment reconstructs one video-local, frame-continuous person trajectory for each occupant class produced by `lxf_test_occupant_aggregation`.

## Files

- `reconstruct_continuous_tracks.py`: reproducible reconstruction and visualization script.
- `README.md`: this experiment description.

## Policy

Only tracklets already labelled `anchor` or `assigned` are eligible. `review` and `noise` tracklets are rejected. A short bounded detection gap of at most 30 frames is labelled `interpolated`; longer and unbounded gaps are labelled `predicted` using one-sided conservative extrapolation. All final coordinates receive a 5-frame temporal median filter, but the raw boxes, state labels, source IDs, and source confidence remain in the TSV for auditability.

The final trajectories are video-local continuity evidence. Predicted and interpolated rows are not visual observations and must not be used as hard ASD or identity evidence.

## Run

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
/home/huteng/anaconda3/envs/lr-asd/bin/python reconstruct_continuous_tracks.py \
  --input-video /home/huteng/xiongyuxiang/tmp2/works/lxf_test/media/lxf_test.mp4 \
  --aggregation-result /all/yiran03-disk1/public_home/xiongyuxiang/tmp2/results/yolo11n_person/lxf_test_occupant_aggregation \
  --output-dir /all/yiran03-disk1/public_home/xiongyuxiang/tmp2/results/yolo11n_person/lxf_test_continuous_tracks
```

Results belong in `/all/yiran03-disk1/public_home/xiongyuxiang/tmp2/results/yolo11n_person/lxf_test_continuous_tracks/`, linked from `works/yolo11n_person/results/lxf_test_continuous_tracks`.
