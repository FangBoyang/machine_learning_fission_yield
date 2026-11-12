#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""wa 族跑批（参数化 warmup 预算）：10 warmup -> 10 finetune -> 1 集成。

产物全部收在一组文件夹里（由 configs/variant_groups.json 经 common.output_path 解析）：
    output/wa_ep{N}/warmup/s01..s10/{data,models}/
    output/wa_ep{N}/ft/s01..s10/{data,models}/
    output/wa_ep{N}/ens/results/          <- 只看这里：集成指标 + yield_vs_A/Z

链条（按用户要求：只有集成出图）：
    warmup  : 01_preprocess + 02_train        （不跑 03/04）
    finetune: 01_preprocess + 02_train        （不跑 03/04）
    ensemble: 05_ensemble + 04_energy_dep     （04 只对集成跑）
05_ensemble 自己从 pkl + checkpoint 算成员预测，不依赖 03 的 eval_report。

用法：
    python -u kan_pipeline/run_wa_sweep.py --epochs 10
日志：
    根目录 run_wa_ep{N}.log（索引）
    output/wa_ep{N}/<stage>/s01/wa_pipeline.log（每成员详细）
"""
import argparse
import datetime
import os
import subprocess
import sys
import threading
import time

PIPE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(PIPE)
PY = sys.executable
N_SEEDS = 10

_idx_lock = threading.Lock()


def index(log_path, msg):
    line = f'[{datetime.datetime.now():%Y-%m-%d %H:%M:%S}] {msg}'
    with _idx_lock:
        print(line, flush=True)
        with open(log_path, 'a', encoding='utf-8') as f:
            f.write(line + '\n')


def child_env():
    return dict(
        os.environ,
        PYTHONPATH=os.path.join(PIPE, 'src'),
        PYTHONIOENCODING='utf-8',
        PYTHONUNBUFFERED='1',
        OMP_NUM_THREADS='2',
        MKL_NUM_THREADS='2',
        OPENBLAS_NUM_THREADS='2',
        NUMEXPR_NUM_THREADS='2',
    )


def variant_dir(variant):
    """复用 common 的注册表解析，避免两处实现漂移。"""
    sys.path.insert(0, os.path.join(PIPE, 'src'))
    from common import variant_output_dir
    return os.path.join(PIPE, 'output', variant_output_dir(variant))


def run_variant(variant, stages):
    """串行跑一个变体的若干阶段。返回 (ok, 阶段摘要)。"""
    vdir = variant_dir(variant)
    os.makedirs(vdir, exist_ok=True)          # 必须先建：日志重定向依赖它
    vlog = os.path.join(vdir, 'wa_pipeline.log')
    ok = True
    t_stages = []
    with open(vlog, 'a', encoding='utf-8') as f:
        f.write(f'\n===== {variant} START {datetime.datetime.now()} =====\n')
        for script in stages:
            t0 = time.time()
            rc = subprocess.call(
                [PY, '-u', os.path.join('src', script),
                 '--config', os.path.join('configs', variant + '.yaml')],
                cwd=PIPE, env=child_env(), stdout=f, stderr=subprocess.STDOUT)
            dt = (time.time() - t0) / 60
            t_stages.append(f'{script}:{rc}')
            f.write(f'>>> {variant} {script} EXIT={rc} ({dt:.2f} min)\n')
            if rc != 0:
                f.write(f'!!! {variant} FAILED at {script}\n')
                ok = False
                break
    return ok, ' '.join(t_stages)


def run_wave(log_path, title, variants, stages):
    index(log_path, f'=== {title}: {len(variants)} 个并行（{">".join(s.split("_")[0] for s in stages)}）===')
    t0 = time.time()
    results = {}

    def worker(v):
        results[v] = run_variant(v, stages)

    threads = []
    for v in variants:
        th = threading.Thread(target=worker, args=(v,))
        th.start()
        threads.append(th)
        time.sleep(0.5)          # 错开启动，避开同时抢 import/CPU 峰值
    for th in threads:
        th.join()

    n_ok = sum(1 for r in results.values() if r[0])
    index(log_path, f'=== {title} 完成: {n_ok}/{len(variants)}（{(time.time()-t0)/60:.1f} min）===')
    for v, (ok, summ) in sorted(results.items()):
        if not ok:
            index(log_path, f'    FAILED: {v}  [{summ}]')
    return n_ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--epochs', type=int, default=10,
                    help='GEF warmup 预算（对应 configs 里 wa*_ep{N}_*）')
    args = ap.parse_args()
    ep = args.epochs
    group = f'wa_ep{ep}'
    log_path = os.path.join(ROOT, f'run_wa_ep{ep}.log')

    warm = [f'wa{i}_gef_isomer_ep{ep}_nodnp' for i in range(1, N_SEEDS + 1)]
    ft = [f'wa{i}_ft_235UALL_ep{ep}_nodnp' for i in range(1, N_SEEDS + 1)]
    ens = f'wa_ens_seed_ep{ep}_nodnp'

    index(log_path, f'wa 族 ep{ep} 开跑：GEF warmup {ep} 轮 -> 235UALL finetune(pat50) -> 10 seed 集成')
    index(log_path, f'输出目录: kan_pipeline/output/{group}/{{warmup,ft}}/s01..s10 + {group}/ens')

    n1 = run_wave(log_path, f'WAVE1 warmup(ep{ep})', warm,
                  ['01_preprocess.py', '02_train.py'])
    if n1 == 0:
        index(log_path, '!!! warmup 全失败，终止')
        return

    n2 = run_wave(log_path, 'WAVE2 finetune', ft,
                  ['01_preprocess.py', '02_train.py'])
    if n2 == 0:
        index(log_path, '!!! finetune 全失败，终止')
        return

    index(log_path, f'=== WAVE3 集成（05 + 04，只有这一支出图）===')
    t0 = time.time()
    ok_ens, summ = run_variant(ens, ['05_ensemble.py', '04_energy_dep.py'])
    index(log_path, f'=== WAVE3 {"OK" if ok_ens else "FAILED"}（{(time.time()-t0)/60:.1f} min）[{summ}] ===')

    res = os.path.join(variant_dir(ens), 'results')
    index(log_path, '=== 结果（只看这个目录）===')
    if os.path.isdir(res):
        for f in sorted(os.listdir(res)):
            index(log_path, f'    {f}')
    else:
        index(log_path, f'!!! 结果目录不存在: {res}')
    index(log_path, 'wa ep%d sweep 全部结束' % ep)


if __name__ == '__main__':
    main()
