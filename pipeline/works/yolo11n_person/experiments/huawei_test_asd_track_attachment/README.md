# lxf Test ASD Track Attachment

This experiment attaches LR-ASD face-track fragments to the final continuous, video-local person trajectories from `lxf_test_continuous_tracks`.

## Inputs

- LR-ASD `pywork/tracks.pckl` and `pywork/scores.pckl` at 25 fps.
- Final 30 fps person trajectories in `continuous_tracks.tsv`.

## Method

Each face frame is mapped by timestamp to its nearest 30 fps video frame. The face center must fall inside a continuous person box; if several boxes cover it, the smallest covering box is selected. Track-level attachment uses the weighted majority of these frame-level associations. Person-track states carry evidence weights: `detected=1.0`, `interpolated=0.5`, `predicted=0.25`.

`interpolated` and `predicted` person boxes are only continuity aids and do not turn a face detection or ASD logit into a stronger observation. The resulting person labels are video-local trajectory labels, not verified identities.

## Run

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
/home/huteng/anaconda3/envs/lr-asd/bin/python attach_asd_tracks.py \
  --input-video /home/huteng/xiongyuxiang/tmp2/works/lxf_test/media/lxf_test.mp4 \
  --asd-result /all/yiran03-disk1/public_home/xiongyuxiang/tmp2/results/LR-ASD/lxf_test_ava \
  --continuous-result /all/yiran03-disk1/public_home/xiongyuxiang/tmp2/results/yolo11n_person/lxf_test_continuous_tracks \
  --output-dir /all/yiran03-disk1/public_home/xiongyuxiang/tmp2/results/yolo11n_person/lxf_test_asd_track_attachment
```

The result directory is linked from `works/yolo11n_person/results/lxf_test_asd_track_attachment`.

## Overlay Video

`render_person_asd_overlay.py` renders the final person trajectories and the LR-ASD face boxes together. Person boxes use the video-local occupant color and a line style for their `detected`/`interpolated`/`predicted` state. Face boxes use green for a non-negative raw ASD logit and red otherwise; their label names both the face-track fragment and its attached person trajectory.
