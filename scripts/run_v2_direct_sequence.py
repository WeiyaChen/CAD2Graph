"""Resumable v2 Qwen Direct VLM supplement, followed by shared evaluation."""
from pathlib import Path
from datetime import datetime, timezone
import json
import os
import subprocess
import sys
import traceback

ROOT = Path(__file__).resolve().parents[1]
VERSION = os.environ.get('CAD2GRAPH_DATASET_VERSION', 'v2').strip().lower()
if VERSION not in {'v2', 'v3'}:
    raise RuntimeError('Unsupported dataset version: ' + VERSION)
BENCH = ROOT / 'output' / VERSION / 'bench/direct_vlm'
STATUS = ROOT / 'output' / VERSION / 'direct_vlm_status.json'


def save(state):
    state['updated_at_utc'] = datetime.now(timezone.utc).isoformat()
    temporary = STATUS.with_suffix('.json.tmp')
    temporary.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding='utf-8')
    temporary.replace(STATUS)


def main():
    state = {'dataset': VERSION, 'model': 'Qwen3.7-Plus', 'status': 'running',
             'pid': __import__('os').getpid(), 'stage': 'inference',
             'started_at_utc': datetime.now(timezone.utc).isoformat(),
             'output_dir': str(BENCH / 'direct_Qwen3.7-Plus')}
    save(state)
    try:
        result = subprocess.call([
            sys.executable, '-u', 'scripts/run_vlm_direct.py',
            '--input-dir', f'input_data/{VERSION}/svg',
            '--output-dir', str(BENCH / 'direct_Qwen3.7-Plus'),
            '--config', f'src/config/settings_{VERSION}.yaml', '--dataset-version', VERSION,
            '--model', 'Qwen3.7-Plus', '--workers', '2', '--timeout', '300',
            '--max-retries', '1'], cwd=ROOT)
        state['inference_returncode'] = result
        if result:
            state['status'] = 'needs_retry'
            save(state)
            return result
        state['stage'] = 'evaluation'
        save(state)
        result = subprocess.call([
            sys.executable, '-u', 'scripts/evaluate_benchmark.py',
            '--bench-dir', str(BENCH), '--gt-dir', f'output/{VERSION}/gt',
            '--label-space-from', f'data/{VERSION}/cad2graph_sagee_gtc.labels.json',
            '--folds-dir', f'data/{VERSION}/holdout_gtc', '--exclude'], cwd=ROOT)
        state.update(status='completed' if result == 0 else 'evaluation_failed',
                     evaluation_returncode=result)
        save(state)
        return result
    except Exception:
        state.update(status='failed', error=traceback.format_exc())
        save(state)
        raise


if __name__ == '__main__':
    raise SystemExit(main())
