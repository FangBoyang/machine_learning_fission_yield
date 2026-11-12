"""Run a freshly prepared matched-control batch with per-process status/logs.

No implicit restart: an existing destination is rejected by prepare_controls.
The returned manifest and live parent/child PIDs distinguish preparation from
actual training. Original checkpoints and frozen preprocessing remain inputs.
"""
from pathlib import Path
import argparse
import datetime as dt
import json
import os
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'pipeline/src'))
from interpretability.transfer_study import prepare_controls, _sha256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-id', required=True)
    parser.add_argument('--families', nargs='+', default=['w'])
    parser.add_argument('--seeds', nargs='+', type=int, default=list(range(1, 7)))
    args = parser.parse_args()
    if Path(args.run_id).name != args.run_id or any(x in args.run_id for x in '\\/:'):
        raise ValueError('run-id must be a single folder name')
    destination = ROOT / 'pipeline/output/interpretability' / args.run_id
    manifest = prepare_controls(ROOT, destination, families=tuple(args.families), seeds=tuple(args.seeds),
        options=dict(device='cpu', name_prefix=args.run_id, python_executable=sys.executable))
    status = dict(status='running', parent_pid=os.getpid(), started_utc=dt.datetime.now(dt.timezone.utc).isoformat(),
                  preparation_manifest=str(destination/'manifest.json'), completed=[], active=None)
    path = destination / 'training_status.json'

    def save():
        temporary = path.with_suffix('.json.tmp')
        temporary.write_text(json.dumps(status, indent=2), encoding='utf-8')
        temporary.replace(path)

    save()
    try:
        for index, record in enumerate(manifest['controls'], 1):
            log = destination / f'{record["variant"]}.log'
            command = list(record['command_argv'])
            command.insert(1, '-u')
            started = time.monotonic()
            print(f'[{index}/{len(manifest["controls"])}] Training {record["variant"]}', flush=True)
            with log.open('xb') as stream:
                process = subprocess.Popen(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT)
                status['active'] = dict(variant=record['variant'], pid=process.pid, log=str(log), command=command)
                save()
                returncode = process.wait()
            if returncode:
                raise RuntimeError(f'{record["variant"]} exited {returncode}; see {log}')
            if _sha256(Path(record['prepared_data_path'])) != record['prepared_data_sha256']:
                raise RuntimeError('Training modified frozen preprocessing')
            import torch
            folder = Path(record['output_dir']) / 'models'
            best_path = folder / f'kan_best_{record["variant"]}.pth'
            best = torch.load(best_path, map_location='cpu', weights_only=False)
            resume = torch.load(folder/f'kan_resume_{record["variant"]}.pth', map_location='cpu', weights_only=False)
            if not all(torch.isfinite(t).all() for t in best['model_state'].values()):
                raise RuntimeError('Nonfinite best checkpoint')
            status['completed'].append(dict(variant=record['variant'], duration_seconds=time.monotonic()-started,
                best_epoch=best['epoch'], completed_epochs=resume['epoch'], best_sha256=_sha256(best_path),
                best_selected_loss=resume['best_loss'], log=str(log)))
            status['active'] = None
            save()
            print(f'Completed {record["variant"]}: best epoch {best["epoch"]}, {time.monotonic()-started:.1f}s', flush=True)
        for original, digest in manifest['source_files_sha256'].items():
            if _sha256(Path(original)) != digest:
                raise RuntimeError(f'Original source changed: {original}')
        status.update(status='complete', completed_utc=dt.datetime.now(dt.timezone.utc).isoformat())
        save()
    except BaseException as exc:
        # Leave active PID in the record if a caller interrupts the parent:
        # that child must be checked before any future restart is considered.
        status.update(status='interrupted' if isinstance(exc, KeyboardInterrupt) else 'failed', error=str(exc))
        save()
        raise


if __name__ == '__main__':
    main()
