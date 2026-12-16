"""Wall-clock stage timings. CPU stages include their I/O, not just CPU time."""
import csv
import time
from contextlib import contextmanager
from pathlib import Path


@contextmanager
def stage_timer(path, stage, video_id='', group_id=''):
    print(f'[CPU][video={video_id}][{stage}] START', flush=True)
    started = time.perf_counter()
    stamp = time.time()
    status, error = 'ok', ''
    try:
        yield
    except BaseException as exc:
        status, error = 'failed', f'{type(exc).__name__}: {exc}'
        raise
    finally:
        elapsed = time.perf_counter() - started
        print(f'[CPU][video={video_id}][{stage}] {status.upper()} {elapsed:.3f}s', flush=True)
        if path is not None:
            path = Path(path)
            path.parent.mkdir(parents=True, exist_ok=True)
            header = not path.exists() or path.stat().st_size == 0
            with path.open('a', newline='', encoding='utf-8') as handle:
                writer = csv.writer(handle)
                if header:
                    writer.writerow(['stage', 'video_id', 'group_id', 'start_unix_s', 'elapsed_s', 'status', 'error'])
                writer.writerow([stage, video_id, group_id, f'{stamp:.6f}',
                                 f'{elapsed:.6f}', status, error])
