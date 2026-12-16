"""Cached, in-process adapters to legacy deterministic postprocessing functions.

Serial only: scoped parser/render overrides are restored after each call.
The numeric algorithms and TSV precision are preserved; no GPU/model loading.
"""
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

from .cpu_timing import stage_timer


class Postprocessor:
    def __init__(self, pipe, render=False):
        self.pipe, self.render = Path(pipe), render
        self.modules = {}

    def load(self, name, relative):
        if name not in self.modules:
            path = self.pipe / relative
            spec = importlib.util.spec_from_file_location('cpu_post_' + name, path)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            self.modules[name] = module
        return self.modules[name]

    def invoke(self, module, args, disabled=()):
        replacements = {'parse_args': lambda: args}
        if not self.render:
            for name in disabled:
                if not callable(getattr(module, name, None)):
                    raise RuntimeError(f'External postprocess API changed: {name}')
                replacements[name] = lambda *a, **kw: []
        originals = {name: getattr(module, name) for name in replacements}
        try:
            for name, value in replacements.items():
                setattr(module, name, value)
            module.main()
        finally:
            for name, value in originals.items():
                setattr(module, name, value)

    def export_scores(self, attachment, output):
        # Preserve the original CSV rounding and output field contracts.
        import csv
        import numpy as np
        from collections import defaultdict
        module = self.load('export', 'works/huawei_test/experiments/huawei_test_person_asd_pipeline/export_person_asd_results.py')
        output.mkdir(parents=True, exist_ok=False)
        groups = defaultdict(list)
        with (attachment / 'face_frame_to_person_trajectory.tsv').open() as handle:
            for row in csv.DictReader(handle, delimiter='\t'):
                if not row['occupant_id'] or not row['asd_logit']:
                    continue
                record = {key: row[key] for key in ('occupant_id', 'video_frame_index', 'video_time_s',
                          'face_track_id', 'face_frame_index', 'asd_logit', 'person_track_status')}
                record['hard_visual_evidence'] = str(row['person_track_status'] == 'detected').lower()
                groups[row['occupant_id']].append(record)
        if not groups:
            raise RuntimeError('No attached ASD score rows were found.')
        all_rows, summaries = [], []
        for occupant in sorted(groups):
            rows = sorted(groups[occupant], key=lambda row: (float(row['video_time_s']), int(row['face_track_id'])))
            module.write_tsv(output / f'{occupant}_asd_scores.tsv', rows)
            all_rows.extend(rows)
            scores = np.asarray([float(row['asd_logit']) for row in rows], dtype=float)
            summaries.append({
                'occupant_id': occupant, 'asd_score_rows': len(rows),
                'face_track_ids': ','.join(sorted({row['face_track_id'] for row in rows}, key=int)),
                'start_s': f"{float(rows[0]['video_time_s']):.3f}",
                'end_s': f"{float(rows[-1]['video_time_s']):.3f}",
                'mean_logit': f'{scores.mean():.6f}', 'median_logit': f'{np.median(scores):.6f}',
                'positive_logit_pct': f'{100 * np.mean(scores >= 0):.3f}',
                'hard_visual_evidence_rows': sum(row['hard_visual_evidence'] == 'true' for row in rows)})
        module.write_tsv(output / 'person_asd_scores.tsv', all_rows)
        module.write_tsv(output / 'person_asd_summary.tsv', summaries)

    def run(self, job, timing):
        from .align_speaker_occupant import align
        base = 'works/yolo11n_person/experiments/'
        continuous = job.out / 'continuous_tracks'
        attachment = job.out / 'asd_track_attachment'
        scores = job.out / 'person_asd_results'
        for path in (continuous, attachment, scores, job.analysis):
            if path.exists():
                raise FileExistsError(path)
        if not job.chars.is_file():
            raise FileNotFoundError('Cached ASR chars required: ' + str(job.chars))
        with stage_timer(timing, '03_occupant_aggregation', job.index):
            module = self.load('aggregate', base + 'huawei_test_occupant_aggregation/aggregate_occupants.py')
            self.invoke(module, SimpleNamespace(tracking_result=job.persons, face_result=job.lr))
        with stage_timer(timing, '04_continuous_tracks', job.index):
            module = self.load('continuous', base + 'huawei_test_continuous_tracks/reconstruct_continuous_tracks.py')
            self.invoke(module, SimpleNamespace(input_video=job.video, aggregation_result=job.persons,
                                                output_dir=continuous),
                        ('render_video', 'mux_audio', 'write_contact_sheet'))
        with stage_timer(timing, '05_attach_asd', job.index):
            module = self.load('attach', base + 'huawei_test_asd_track_attachment/attach_asd_tracks.py')
            self.invoke(module, SimpleNamespace(input_video=job.video, asd_result=job.lr,
                        continuous_result=continuous, output_dir=attachment, face_fps=25.0),
                        ('render_contact_sheet',))
        with stage_timer(timing, '06_export_asd', job.index):
            self.export_scores(attachment, scores)
        with stage_timer(timing, '07_speaker_alignment', job.index):
            align(SimpleNamespace(segments=job.segments, chars_tsv=job.chars, asd_dir=scores,
                                   out_dir=job.analysis))
        for path in (continuous, attachment):
            metadata = path / 'metadata.json'
            data = json.loads(metadata.read_text())
            data['render_enabled'] = self.render
            metadata.write_text(json.dumps(data, indent=2) + '\n')
