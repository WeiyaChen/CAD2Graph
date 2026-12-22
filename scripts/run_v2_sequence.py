"""Resume the traditional experiment sequence on a versioned dataset.

This is a technical rerun: annotation and source-independence review remains pending.
Runs the requested GLM-5.3 / DeepSeek-V4-Flash-0731 models when API probes pass.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]
VERSION = os.environ.get('CAD2GRAPH_DATASET_VERSION', 'v2').strip().lower()
if VERSION not in {'v2', 'v3'}:
    raise RuntimeError('Unsupported dataset version: ' + VERSION)
OUT = ROOT / 'output' / VERSION
PYTHON = Path(sys.executable)
TRAIN_PYTHON = Path(os.environ.get('CAD2GRAPH_TRAIN_PYTHON') or sys.executable)
COMMON = f'output/{VERSION}/bench/common'
LABELS = f'data/{VERSION}/cad2graph_sagee_gtc.labels.json'
FOLDS = f'data/{VERSION}/holdout_gtc'
GT_DIR = f'output/{VERSION}/gt'
SVG_DIR = ROOT / 'input_data' / VERSION / 'svg'
PICKLE_DIR = ROOT / 'input_data' / VERSION / 'pickle'
PROFILE = f'src/config/settings_{VERSION}.yaml'
STATUS = OUT / 'execution_status.json'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def now():
    return datetime.now(timezone.utc).isoformat()


def save(state):
    state['updated_at_utc'] = now()
    tmp = STATUS.with_suffix('.tmp')
    tmp.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding='utf-8')
    tmp.replace(STATUS)
    lines = [f'# {VERSION} 执行状态', '', f'状态：{state["status"]}', '',
             '范围：v1 传统基线矩阵、SAGE-E 五折训练、两个请求的 LLM（以 API 可用性为准）。',
             '本轮为技术复跑，标注质量与同源/近重复关系仍待复核，尚不作为正式论文结果。', '']
    for name, row in state['stages'].items():
        lines.append(f'- {name}: {row["status"]}' + (f' — {row["log"]}' if row.get('log') else ''))
    if state.get('deferred_models'):
        lines += ['', 'API 暂不可用：' + ', '.join(state['deferred_models'])]
    (OUT / '执行状态.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')


def environment(online=False, model=None):
    env = os.environ.copy()
    env.update(PYTHONIOENCODING='utf-8', PYTHONUTF8='1', MPLBACKEND='Agg',
               CAD2GRAPH_CONFIG=PROFILE, OMP_NUM_THREADS='1',
               MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', CAD2GRAPH_BENCH_SKIP_PREVIEW='1')
    if online:
        env.pop('CAD2GRAPH_SKIP_DOTENV', None)
        env.pop('CAD_RULE_CHECKER_SKIP_DOTENV', None)
    else:
        env['CAD2GRAPH_SKIP_DOTENV'] = '1'
    if model:
        env['CAD2GRAPH_LLM_MODEL'] = model
    return env


def run_stage(state, name, cmd, *, online=False, model=None):
    prior = state['stages'].get(name, {})
    if prior.get('status') == 'completed':
        return
    log = OUT / 'logs' / (name + '.log')
    log.parent.mkdir(parents=True, exist_ok=True)
    state['stages'][name] = {'status': 'running', 'started_at_utc': now(), 'log': str(log)}
    save(state)
    print(f'START {name}', flush=True)
    with log.open('a', encoding='utf-8') as stream:
        result = subprocess.run([str(x) for x in cmd], cwd=ROOT,
                                env=environment(online, model), stdout=stream, stderr=subprocess.STDOUT)
    row = state['stages'][name]
    row.update(status='completed' if result.returncode == 0 else 'failed',
               returncode=result.returncode, finished_at_utc=now())
    save(state)
    if result.returncode:
        raise RuntimeError(f'{name} failed; see {log}')
    print(f'DONE {name}', flush=True)


def bench(directory, names, *, canonical=None, model=None, weak=False):
    cmd = [PYTHON, '-u', 'scripts/run_benchmark.py', '--gt-dir', GT_DIR,
           '--target-dir', SVG_DIR, '--bench-dir', directory,
           '--labels-from', LABELS, '--folds-dir', FOLDS, '--workers',
           str(max(1, min(4, int(os.environ.get('CAD2GRAPH_LLM_WORKERS', '2'))))) if model else '2']
    if canonical:
        cmd += ['--canonical-bench-dir', canonical]
    for name in names:
        cmd += ['--run', name]
    if model:
        cmd += ['--required-llm-model', model]
    if weak:
        cmd += ['--llm-topology-context', 'weak']
    return cmd


def evaluate(directory):
    return [PYTHON, '-u', 'scripts/evaluate_benchmark.py', '--bench-dir', directory,
            '--gt-dir', GT_DIR, '--label-space-from', LABELS, '--folds-dir', FOLDS,
            '--out-json', str(Path(directory) / 'scores.json')]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    # Bind resume to the exact GT corpus and generated instance-prediction sidecars.
    gt = json.loads((OUT / 'gt_manifest.json').read_text(encoding='utf-8'))['drawings']
    if len(gt) != 140 or any(r['status'] != 'generated' or r['readable_spaces'] < 3 for r in gt):
        raise RuntimeError('Need 140 successfully generated GT graphs with >=3 usable spaces')
    for row in gt:
        path = OUT / 'gt' / (row['drawing_id'] + '_gt.jsonld')
        if sha(path) != row['gt_sha256']:
            raise RuntimeError('GT hash mismatch: ' + row['drawing_id'])
        if not (PICKLE_DIR / (row['drawing_id'] + '.provenance.json')).is_file():
            raise RuntimeError(f'Missing {VERSION} instance provenance: ' + row['drawing_id'])
    fingerprint = hashlib.sha256(json.dumps(sorted((r['drawing_id'], r['gt_sha256']) for r in gt)).encode()).hexdigest()
    state = json.loads(STATUS.read_text(encoding='utf-8')) if STATUS.exists() else {
        'dataset': VERSION, 'gt_fingerprint': fingerprint, 'status': 'running', 'stages': {},
        'formal_annotation_acceptance': False, 'split_protocol': 'v1 drawing-wise 5-fold, seed 42; duplicate grouping review pending',
        'deferred_models': []}
    if state['gt_fingerprint'] != fingerprint:
        raise RuntimeError('GT changed since sequence started; use a new run rather than mixing results')
    if state.get('status') == 'paused':
        state['resumed_at_utc'] = now()
    state['status'] = 'running'
    state['resume_requires_explicit_user_instruction'] = False
    state['requested_models'] = json.loads((ROOT / 'src/config/v2_models.json').read_text(encoding='utf-8'))['models']
    state['performance_settings'] = {
        'llm_workers': max(1, min(4, int(os.environ.get('CAD2GRAPH_LLM_WORKERS', '2')))),
        'skip_batch_previews': True, 'resume_completed_outputs': True,
    }
    save(state)
    try:
        run_stage(state, '01_GT_contours_TextMatching', bench(COMMON, ['type_TextMatching']))
        run_stage(state, '02_export_SAGEE', [PYTHON, '-u', 'scripts/export_sagee_dataset.py',
                  '--jsonld-dir', COMMON + '/type_TextMatching', '--gt-dir', GT_DIR,
                  '--out', f'data/{VERSION}/cad2graph_sagee_gtc', '--space', 'CORE'])
        run_stage(state, '03_train_SAGEE_5fold', [TRAIN_PYTHON, '-u', 'scripts/train_sagee.py',
                  '--dataset', f'data/{VERSION}/cad2graph_sagee_gtc.npz', '--cv', '5', '--epochs', '200',
                  '--seed', '42', '--select', 'final', '--device', 'cpu', '--labels-from', LABELS,
                  '--emit-folds', FOLDS, '--export-weights', f'data/{VERSION}/sagee_gtc.npz',
                  '--out-json', f'data/{VERSION}/sagee_gtc.cv.json'])
        run_stage(state, '04_CDT_RGP_SAGEE_TextMatching', bench(COMMON, [
                  'contour_CDT', 'contour_RGP', 'type_SAGEE',
                  'e2e_CDT_SAGEE', 'e2e_RGP_SAGEE', 'e2e_CDT_TextMatching', 'e2e_RGP_TextMatching']))
        # VFS setup is performed separately in its own Conda environment.
        ready = OUT / 'runtime/vfs_ready.json'
        start = time.monotonic()
        while not ready.exists():
            state['stages']['05_VecFloorSeg'] = {'status': 'waiting_for_conda_environment'}
            save(state)
            if time.monotonic() - start > 7200:
                raise RuntimeError('VecFloorSeg environment not ready; resume when setup is verified')
            time.sleep(15)
        runtime = json.loads(ready.read_text(encoding='utf-8'))
        linux_root = runtime['project_root']
        cmd = ['wsl.exe', '-d', 'Ubuntu', '--cd', str(ROOT), '--', 'env',
               'CAD2GRAPH_CONFIG=' + linux_root + f'/src/config/settings_{VERSION}.yaml',
               'CAD2GRAPH_SKIP_DOTENV=1', 'MPLBACKEND=Agg', 'PYTHONUNBUFFERED=1',
               'VECFLOORSEG_PYTHON=' + runtime['python'], 'VECFLOORSEG_ROOT=' + runtime['vf_root'],
               'VECFLOORSEG_CKPT=' + linux_root + '/models/selected/VecFloorSeg/best1.ckpt', runtime['python'],
               'scripts/run_benchmark.py', '--run', 'contour_VecFloorSeg', '--gt-dir', GT_DIR,
               '--target-dir', linux_root + f'/input_data/{VERSION}/svg', '--bench-dir', f'output/{VERSION}/bench/vfs_only']
        run_stage(state, '05_VecFloorSeg', cmd)
        source = OUT / 'bench/vfs_only/contour_VecFloorSeg'
        target = ROOT / COMMON / 'contour_VecFloorSeg'
        shutil.copytree(source, target, dirs_exist_ok=True)
        run_stage(state, '06_VFS_classification', bench(COMMON,
                  ['e2e_VecFloorSeg_SAGEE', 'e2e_VecFloorSeg_TextMatching'], canonical=COMMON))
        run_stage(state, '07_evaluate_common', evaluate(COMMON))
        if os.environ.get('CAD2GRAPH_OFFLINE_ONLY', '').strip().lower() in {'1', 'true', 'yes'}:
            state['status'] = 'offline_completed'
            state['online_stages_pending'] = True
            state['resume_requires_explicit_user_instruction'] = True
            save(state)
            print('OFFLINE STAGES COMPLETE; online LLM stages were not started')
            return
        model_plan = json.loads((ROOT / 'src/config/v2_models.json').read_text(encoding='utf-8'))
        # Resume the currently active model first; do not jump back to an earlier
        # model's failed items while another model is making progress.
        active_models = {model for model in model_plan['models']
                         if any(name.startswith(model + '_') and row['status'] in ('running', 'paused')
                                for name, row in state['stages'].items())}
        models = sorted(model_plan['models'], key=lambda model: model not in active_models)
        state['model_execution_order'] = models
        save(state)
        for model in models:
            state['stages'].pop('probe_' + model, None)
            run_stage(state, 'probe_' + model, [PYTHON, 'scripts/probe_v2_llm.py', '--model', model], online=True)
            availability = json.loads((OUT / 'llm_availability.json').read_text(encoding='utf-8'))
            available = next(r for r in availability['models'] if r['model'] == model)['available']
            if not available:
                if model not in state['deferred_models']:
                    state['deferred_models'].append(model)
                save(state)
                continue
            state['deferred_models'] = [x for x in state['deferred_models'] if x != model]
            directory = f'output/{VERSION}/bench/' + model
            try:
                run_stage(state, model + '_main', bench(directory, ['type_LLMMultiStage',
                          'e2e_CDT_LLMMultiStage', 'e2e_RGP_LLMMultiStage', 'e2e_VecFloorSeg_LLMMultiStage'],
                          canonical=COMMON, model=model), online=True, model=model)
                run_stage(state, model + '_evaluation', evaluate(directory), online=True, model=model)
                weak = directory + '/weak_topology'
                run_stage(state, model + '_weak_topology', bench(weak,
                          ['type_LLMMultiStage', 'e2e_RGP_LLMMultiStage'], canonical=COMMON,
                          model=model, weak=True), online=True, model=model)
                run_stage(state, model + '_weak_evaluation', evaluate(weak), online=True, model=model)
                state.setdefault('model_errors', {}).pop(model, None)
            except RuntimeError as exc:
                state.setdefault('model_errors', {})[model] = str(exc)
                save(state)
        state['status'] = 'finished_with_model_errors' if state.get('model_errors') else 'completed_for_available_models'
        save(state)
    except Exception as exc:
        state.update(status='stopped_on_error', error=str(exc))
        save(state)
        raise


if __name__ == '__main__':
    main()
