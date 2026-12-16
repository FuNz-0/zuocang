"""Self-contained pyannote Community-1 speaker diarization adapter.

This module is integrated into 1124_infer_batch.  It does not import the
sibling pyannote-community1 project; only third-party packages such as
pyannote.audio / torch / torchcodec are used at runtime.
"""
from __future__ import annotations

import csv
from dataclasses import dataclass
import json
import os
from pathlib import Path
import shutil
import time
from types import SimpleNamespace
from typing import Any

MODEL_ID = 'pyannote/speaker-diarization-community-1'


@dataclass(frozen=True)
class Segment:
    start: float
    end: float
    speaker: str

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)

    def as_dict(self) -> dict[str, float | str]:
        return {'start': round(self.start, 6), 'end': round(self.end, 6), 'speaker': self.speaker}


def _annotation_segments(annotation: Any) -> list[Segment]:
    return [
        Segment(float(turn.start), float(turn.end), str(speaker))
        for turn, _, speaker in annotation.itertracks(yield_label=True)
    ]


def _union_duration(segments: list[Segment]) -> float:
    if not segments:
        return 0.0
    intervals = sorted((segment.start, segment.end) for segment in segments)
    total = 0.0
    current_start, current_end = intervals[0]
    for start, end in intervals[1:]:
        if start <= current_end:
            current_end = max(current_end, end)
        else:
            total += current_end - current_start
            current_start, current_end = start, end
    return total + current_end - current_start


def overlap_seconds(segments: list[Segment]) -> float:
    speech_seconds = _union_duration(segments)
    total_seconds = sum(segment.duration for segment in segments)
    return max(0.0, total_seconds - speech_seconds)


def has_overlap(segments: list[Segment], tolerance: float = 1e-6) -> bool:
    ordered = sorted(segments, key=lambda item: (item.start, item.end))
    furthest_end = float('-inf')
    for segment in ordered:
        if segment.start < furthest_end - tolerance:
            return True
        furthest_end = max(furthest_end, segment.end)
    return False


@dataclass
class DiarizationBundle:
    audio: Path
    duration: float
    complete: list[Segment]
    non_conflict: list[Segment]
    model: str
    device: str

    @property
    def speakers(self) -> list[str]:
        return sorted({segment.speaker for segment in self.complete})

    @property
    def complete_overlap_seconds(self) -> float:
        return overlap_seconds(self.complete)

    @property
    def non_conflict_overlap_seconds(self) -> float:
        return overlap_seconds(self.non_conflict)

    def summary(self, inference_seconds: float | None = None) -> dict[str, Any]:
        payload: dict[str, Any] = {
            'model': self.model,
            'device': self.device,
            'audio': str(self.audio),
            'duration_seconds': round(self.duration, 6),
            'num_speakers': len(self.speakers),
            'speakers': self.speakers,
            'complete': {
                'description': 'Complete output; overlapping speech is preserved.',
                'segment_count': len(self.complete),
                'overlap_seconds': round(self.complete_overlap_seconds, 6),
                'has_overlap': has_overlap(self.complete),
            },
            'non_conflict': {
                'description': 'Official exclusive output; at most one speaker at any time.',
                'segment_count': len(self.non_conflict),
                'overlap_seconds': round(self.non_conflict_overlap_seconds, 6),
                'has_overlap': has_overlap(self.non_conflict),
            },
        }
        if inference_seconds is not None:
            payload['inference_seconds'] = round(inference_seconds, 6)
            payload['rtf'] = round(inference_seconds / self.duration, 6) if self.duration else None
        return payload


class Community1Diarizer:
    """Load Community-1 once and return complete + exclusive diarization."""

    def __init__(self, pipeline: Any, model: str, device: str) -> None:
        self._pipeline = pipeline
        self.model = model
        self.device = device

    @classmethod
    def from_pretrained(
        cls,
        model: str | Path = MODEL_ID,
        token: str | None = None,
        device: str = 'auto',
        offline: bool = False,
    ) -> 'Community1Diarizer':
        os.environ.setdefault('PYANNOTE_METRICS_ENABLED', '0')
        if offline:
            os.environ['HF_HUB_OFFLINE'] = '1'
            os.environ['TRANSFORMERS_OFFLINE'] = '1'
        import torch
        from pyannote.audio import Pipeline

        selected_model = str(model)
        selected_path = Path(selected_model)
        checkpoint: str | Path = selected_path if selected_path.exists() else selected_model
        pipeline = Pipeline.from_pretrained(checkpoint, token=token)
        if pipeline is None:
            raise RuntimeError(
                f'Could not load {selected_model!r}. Accept the model license and provide HF_TOKEN, '
                'or pass a local model directory with DIARIZATION_MODEL.'
            )

        if device == 'auto':
            selected_device = 'cuda' if torch.cuda.is_available() else 'cpu'
        elif device in {'cpu', 'cuda'}:
            selected_device = device
        else:
            raise ValueError('device must be one of: auto, cpu, cuda')
        if selected_device == 'cuda' and not torch.cuda.is_available():
            raise RuntimeError('CUDA was requested but is not available in this Python environment.')
        if selected_device != 'cpu':
            pipeline.to(torch.device(selected_device))
        return cls(pipeline=pipeline, model=selected_model, device=selected_device)

    def process(
        self,
        audio: str | Path,
        num_speakers: int | None = None,
        min_speakers: int | None = None,
        max_speakers: int | None = None,
        streaming: bool = False,
    ) -> DiarizationBundle:
        audio_path = Path(audio).expanduser().resolve()
        if not audio_path.is_file():
            raise FileNotFoundError(audio_path)

        kwargs: dict[str, int] = {}
        if num_speakers is not None:
            kwargs['num_speakers'] = int(num_speakers)
        else:
            if min_speakers is not None:
                kwargs['min_speakers'] = int(min_speakers)
            if max_speakers is not None:
                kwargs['max_speakers'] = int(max_speakers)

        output = self._pipeline(str(audio_path), preload=not streaming, **kwargs)
        complete_annotation = getattr(output, 'speaker_diarization', output)
        exclusive_annotation = getattr(output, 'exclusive_speaker_diarization', None)
        if exclusive_annotation is None:
            raise RuntimeError(
                'This pyannote pipeline does not return exclusive_speaker_diarization. '
                'Install pyannote.audio 4.0.x and use the Community-1 pipeline.'
            )

        duration = 0.0
        try:
            from torchcodec.decoders import AudioDecoder
            duration = float(AudioDecoder(str(audio_path)).metadata.duration_seconds_from_header)
        except Exception:
            import torchaudio
            info = torchaudio.info(str(audio_path))
            duration = float(info.num_frames) / float(info.sample_rate)

        return DiarizationBundle(
            audio=audio_path,
            duration=duration,
            complete=_annotation_segments(complete_annotation),
            non_conflict=_annotation_segments(exclusive_annotation),
            model=self.model,
            device=self.device,
        )


def _segments_payload(bundle: DiarizationBundle, mode: str) -> dict:
    segments = bundle.complete if mode == 'complete' else bundle.non_conflict
    overlap = bundle.complete_overlap_seconds if mode == 'complete' else bundle.non_conflict_overlap_seconds
    return {
        'mode': mode,
        'model': bundle.model,
        'device': bundle.device,
        'audio': str(bundle.audio),
        'duration_seconds': round(bundle.duration, 6),
        'num_speakers': len(bundle.speakers),
        'speakers': bundle.speakers,
        'segment_count': len(segments),
        'overlap_seconds': round(overlap, 6),
        'segments': [segment.as_dict() for segment in segments],
    }


def _write_text(path: Path, segments: list[Segment]) -> None:
    lines = [f'{segment.start:.3f}\t{segment.end:.3f}\t{segment.speaker}' for segment in segments]
    path.write_text('\n'.join(lines) + ('\n' if lines else ''), encoding='utf-8')


def _write_rttm(path: Path, uri: str, segments: list[Segment]) -> None:
    lines = [
        'SPEAKER {uri} 1 {start:.3f} {duration:.3f} <NA> <NA> {speaker} <NA> <NA>'.format(
            uri=uri, start=segment.start, duration=segment.duration, speaker=segment.speaker)
        for segment in segments
    ]
    path.write_text('\n'.join(lines) + ('\n' if lines else ''), encoding='utf-8')


def _write_mode(bundle: DiarizationBundle, root: Path, mode: str) -> None:
    target = root / mode
    target.mkdir(parents=True, exist_ok=True)
    segments = bundle.complete if mode == 'complete' else bundle.non_conflict
    (target / 'segments.json').write_text(
        json.dumps(_segments_payload(bundle, mode), ensure_ascii=False, indent=2) + '\n',
        encoding='utf-8')
    _write_text(target / 'diarization.txt', segments)
    _write_rttm(target / 'diarization.rttm', bundle.audio.stem, segments)


def write_bundle(bundle: DiarizationBundle, output_dir: str | Path, inference_seconds: float | None = None) -> dict:
    root = Path(output_dir).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    _write_mode(bundle, root, 'complete')
    _write_mode(bundle, root, 'non_conflict')
    summary = bundle.summary(inference_seconds=inference_seconds)
    summary['output_dir'] = str(root)
    summary['artifacts'] = {
        'complete': {
            'segments_json': str(root / 'complete' / 'segments.json'),
            'txt': str(root / 'complete' / 'diarization.txt'),
            'rttm': str(root / 'complete' / 'diarization.rttm'),
        },
        'non_conflict': {
            'segments_json': str(root / 'non_conflict' / 'segments.json'),
            'txt': str(root / 'non_conflict' / 'diarization.txt'),
            'rttm': str(root / 'non_conflict' / 'diarization.rttm'),
        },
    }
    (root / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    return summary


def append_infer_time(path: Path, start_ts: float, model: str, output_path: Path, note: str = '') -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    end_ts = time.time()
    write_header = (not path.exists()) or path.stat().st_size == 0
    with path.open('a', newline='', encoding='utf-8') as handle:
        writer = csv.writer(handle)
        if write_header:
            writer.writerow(['node_id', 'node_name', 'model', 'start_time', 'end_time',
                             'elapsed_s', 'status', 'output', 'note'])
        writer.writerow([
            'M0', 'speaker_diarization_pyannote_community1', model,
            time.strftime('%Y-%m-%dT%H:%M:%S', time.localtime(start_ts)),
            time.strftime('%Y-%m-%dT%H:%M:%S', time.localtime(end_ts)),
            f'{end_ts - start_ts:.3f}', 'ok', str(output_path), note,
        ])


def write_segments_tsv(path: Path, segments: list[Segment]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='', encoding='utf-8') as handle:
        writer = csv.writer(handle, delimiter='\t')
        writer.writerow(['speaker', 'time_range'])
        for segment in sorted(segments, key=lambda item: (item.start, item.end, item.speaker)):
            if segment.end <= segment.start:
                continue
            writer.writerow([segment.speaker, f'{segment.start:.3f}s -> {segment.end:.3f}s'])


def run_diarization(args: SimpleNamespace, diarizer: Community1Diarizer | None = None) -> Path:
    audio = Path(args.audio).expanduser().resolve()
    out_dir = Path(args.output_dir).expanduser().resolve()
    mode = getattr(args, 'mode', 'complete')
    if mode not in {'complete', 'non_conflict'}:
        raise ValueError('diarization mode must be complete or non_conflict')
    started = time.time()
    if diarizer is None:
        diarizer = Community1Diarizer.from_pretrained(
            model=getattr(args, 'model', MODEL_ID),
            token=getattr(args, 'token', None),
            device=getattr(args, 'device', 'auto'),
            offline=getattr(args, 'offline', False),
        )
    bundle = diarizer.process(
        audio,
        num_speakers=getattr(args, 'num_speakers', None),
        min_speakers=getattr(args, 'min_speakers', None),
        max_speakers=getattr(args, 'max_speakers', None),
        streaming=getattr(args, 'streaming', False),
    )
    inference_seconds = time.time() - started
    write_bundle(bundle, out_dir, inference_seconds=inference_seconds)
    tsv = out_dir / 'speaker_segments.tsv'
    write_segments_tsv(tsv, bundle.complete if mode == 'complete' else bundle.non_conflict)
    infer_time = getattr(args, 'infer_time_csv', None)
    if infer_time:
        append_infer_time(Path(infer_time), started, getattr(diarizer, 'model', str(getattr(args, 'model', MODEL_ID))),
                          tsv, note=f'mode={mode}; speakers={len(bundle.speakers)}')
    return tsv


def copy_segments(src: Path, dst: Path) -> Path:
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, dst)
    return dst
