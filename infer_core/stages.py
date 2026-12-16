#!/usr/bin/env python3
"""One concise function per inference stage.

The heavy model implementations stay in the original project directories; this
module is the cleaned inference wiring layer.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

from .runner import base_env, refuse_existing, require_dir, require_file, run_cmd


@dataclass(frozen=True)
class InferPaths:
    root: Path
    pipe: Path
    python_bin: Path
    input_video: Path
    output_dir: Path
    segments_tsv: Path
    analysis_out: Path
    lr_asd_weight: Path
    yolo_weight: Path
    yolo_device: str = "0"
    crop_sr: str = "none"
    asr_device: str = "cuda:0"
    visual_parallel: bool = False
    precomputed_chars_tsv: Path | None = None

    @property
    def lr_asd_project(self) -> Path:
        return self.pipe / "works/LR-ASD"

    @property
    def yolo_project(self) -> Path:
        return self.pipe / "works/yolo11n_person"

    @property
    def pipeline_scripts(self) -> Path:
        return self.pipe / "works/huawei_test/experiments/huawei_test_person_asd_pipeline"

    @property
    def lr_asd_result(self) -> Path:
        return self.output_dir / "lr_asd"

    @property
    def person_result(self) -> Path:
        return self.output_dir / "person_aggregation"

    @property
    def continuous_result(self) -> Path:
        return self.output_dir / "continuous_tracks"

    @property
    def attachment_result(self) -> Path:
        return self.output_dir / "asd_track_attachment"

    @property
    def person_asd_result(self) -> Path:
        return self.output_dir / "person_asd_results"

    @property
    def chars_tsv(self) -> Path:
        return self.precomputed_chars_tsv or (self.output_dir / "asr_chars.tsv")


def validate_inputs(cfg: InferPaths) -> None:
    for path in (cfg.input_video, cfg.segments_tsv, cfg.lr_asd_weight, cfg.yolo_weight, cfg.python_bin):
        require_file(path)
    for path in (cfg.pipe, cfg.lr_asd_project, cfg.yolo_project, cfg.pipeline_scripts):
        require_dir(path)
    refuse_paths = [
        cfg.lr_asd_result,
        cfg.person_result,
        cfg.continuous_result,
        cfg.attachment_result,
        cfg.person_asd_result,
        cfg.analysis_out,
    ]
    if cfg.precomputed_chars_tsv is None:
        refuse_paths.append(cfg.chars_tsv)
    else:
        require_file(cfg.precomputed_chars_tsv)
    refuse_existing(refuse_paths)


def env_for_pipeline(cfg: InferPaths) -> dict[str, str]:
    return base_env({
        "LR_ASD_PYTHON": str(cfg.python_bin),
        "YOLO_DEVICE": cfg.yolo_device,
        "CROP_SR": cfg.crop_sr,
        "CROP_SR_MODEL_ROOT": str(cfg.pipe / "models/RealViformer"),
        "CROP_LOSSLESS": "1",
        "REALVIFORMER_REPO": str(cfg.pipe / "third_party/RealViformer"),
        "INFER_TIME_CSV": str(cfg.output_dir / "infer_time.csv"),
    })


def run_lr_asd(cfg: InferPaths) -> None:
    run_cmd(
        "01 face detect/track + LR-ASD logits",
        ["bash", cfg.lr_asd_project / "experiments/huawei_test_ava/run_inference.sh", cfg.lr_asd_result, cfg.input_video, cfg.lr_asd_weight],
        cwd=cfg.root,
        env=env_for_pipeline(cfg),
    )


def run_person_tracking(cfg: InferPaths) -> None:
    run_cmd(
        "02 YOLO11n person detection + ByteTrack",
        [
            cfg.python_bin,
            cfg.yolo_project / "experiments/huawei_test_occupant_aggregation/run_person_tracking.py",
            "--input-video", cfg.input_video,
            "--weights", cfg.yolo_weight,
            "--tracker", cfg.yolo_project / "experiments/huawei_test_occupant_aggregation/bytetrack_cabin.yaml",
            "--output-dir", cfg.person_result,
            "--confidence", "0.15",
            "--image-size", "640",
            "--device", cfg.yolo_device,
        ],
        cwd=cfg.root,
        env=env_for_pipeline(cfg),
    )


def run_occupant_aggregation(cfg: InferPaths) -> None:
    run_cmd(
        "03 tracklets -> video-local occupants",
        [cfg.python_bin, cfg.yolo_project / "experiments/huawei_test_occupant_aggregation/aggregate_occupants.py", "--tracking-result", cfg.person_result, "--face-result", cfg.lr_asd_result],
        cwd=cfg.root,
        env=env_for_pipeline(cfg),
    )


def run_continuous_tracks(cfg: InferPaths) -> None:
    run_cmd(
        "04 continuous occupant trajectories",
        [cfg.python_bin, cfg.yolo_project / "experiments/huawei_test_continuous_tracks/reconstruct_continuous_tracks.py", "--input-video", cfg.input_video, "--aggregation-result", cfg.person_result, "--output-dir", cfg.continuous_result],
        cwd=cfg.root,
        env=env_for_pipeline(cfg),
    )


def run_attach_faces(cfg: InferPaths) -> None:
    run_cmd(
        "05 attach face ASD scores to occupants",
        [cfg.python_bin, cfg.yolo_project / "experiments/huawei_test_asd_track_attachment/attach_asd_tracks.py", "--input-video", cfg.input_video, "--asd-result", cfg.lr_asd_result, "--continuous-result", cfg.continuous_result, "--output-dir", cfg.attachment_result],
        cwd=cfg.root,
        env=env_for_pipeline(cfg),
    )


def run_export_person_asd(cfg: InferPaths) -> None:
    run_cmd(
        "06 export occupant-level ASD score table",
        [cfg.python_bin, cfg.pipeline_scripts / "export_person_asd_results.py", "--attachment-result", cfg.attachment_result, "--output-dir", cfg.person_asd_result],
        cwd=cfg.root,
        env=env_for_pipeline(cfg),
    )


def run_asr_chars(cfg: InferPaths) -> None:
    run_cmd(
        "ASR branch: Qwen3-ASR + forced alignment chars",
        [cfg.python_bin, Path(__file__).with_name("transcribe_chars.py"), "--audio", cfg.input_video, "--out", cfg.chars_tsv, "--device", cfg.asr_device],
        cwd=cfg.root,
        env=env_for_pipeline(cfg),
    )


def run_speaker_alignment(cfg: InferPaths) -> None:
    cmd = [cfg.python_bin, Path(__file__).with_name("align_speaker_occupant.py"), "--audio", cfg.input_video, "--segments", cfg.segments_tsv, "--asd-dir", cfg.person_asd_result, "--out-dir", cfg.analysis_out, "--device", cfg.asr_device]
    if cfg.chars_tsv.exists():
        cmd += ["--chars-tsv", cfg.chars_tsv]
    run_cmd(
        "07 speaker/occupant assignment",
        cmd,
        cwd=cfg.root,
        env=env_for_pipeline(cfg),
    )


def run_visual_branch(cfg: InferPaths) -> None:
    run_lr_asd(cfg)
    run_person_tracking(cfg)
    run_occupant_aggregation(cfg)
    run_continuous_tracks(cfg)
    run_attach_faces(cfg)
    run_export_person_asd(cfg)


def run_all(cfg: InferPaths) -> None:
    validate_inputs(cfg)
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    if cfg.visual_parallel and cfg.precomputed_chars_tsv is None:
        # Parallel branch split:
        # - visual branch produces person_asd_scores.tsv
        # - audio branch produces reusable ASR char timestamps
        # Final speaker/occupant assignment waits for both.
        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = [pool.submit(run_visual_branch, cfg), pool.submit(run_asr_chars, cfg)]
            for future in futures:
                future.result()
    else:
        run_visual_branch(cfg)
    run_speaker_alignment(cfg)
