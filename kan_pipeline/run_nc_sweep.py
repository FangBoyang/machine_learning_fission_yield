#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""nc 族跑批：10 组（delta^2=1e-10..1e-1）x 10 seed，仅在 235UALL 上从零训练。

每组链条（组内 10 成员并行 -> 05_ensemble -> 04_energy_dep 出曲线）：
    10 x (01_preprocess + 02_train)  ->  05_ensemble  ->  04_energy_dep
不跑 03_evaluate：05_ensemble 自己从 pkl + checkpoint 算预测（见其 _load_member）。

产物落在 output/<group>/{s01..s10,ens}/（由 configs/variant_groups.json 经
common.output_path 解析），共 10 个组目录，不平铺。

用法：  python -u kan_pipeline/run_nc_sweep.py
日志：  根目录 run_nc.log（索引） + output/<group>/<member>/nc_pipeline.log
"""
import os
import subprocess
import sys
import threading
import time
import datetime

PIPE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(PIPE)
PY = sys.executable
INDEX_LOG = os.path.join(ROOT, 'run_nc.log')

DELTA2_LIST = ['1e-10', '1e-9', '1e-8', '1e-7', '1e-6',
               '1e-5', '1e-4', '1e-3', '1e-2', '1e-1']
N_SEEDS = 10
MAX_PARALLEL = 10          # 每波 10 并行（14物理核 / 每任务2线程）
THREADS = '2'

_idx_lock = threading.Lock()


def index(msg):
    line = f'[{datetime.datetime.now():%Y-%m-%d %H:%M:%S}] {msg}'
    with _idx_lock:
        print(line, flush=True)
        with open(INDEX_LOG, 'a', encoding='utf-8') as f:
            f.write(line + '\n')


def child_env():
    """子进程环境：强制 utf-8（重定向/计划任务下 stdout 可能是 GBK，
    非 ASCII print 会 UnicodeEncodeError 秒杀训练 —— 本项目踩过两次），
    并限制线程数（10 并行 x 2 线程 ≈ 20 逻辑核）。"""
    return dict(
        os.environ,
        PYTHONPATH=os.path.join(PIPE, 'src'),
        PYTHONIOENCODING='utf-8',
        PYTHONUNBUFFERED='1',
        OMP_NUM_THREADS=THREADS,
        MKL_NUM_THREADS=THREADS,
        OPENBLAS_NUM_THREADS=THREADS,
        NUMEXPR_NUM_THREADS=THREADS,
    )


def variant_dir(variant):
    """变体产物目录。与 common.output_path 共用同一份注册表逻辑（直接复用，
    避免两处实现漂移）。"""
    sys.path.insert(0, os.path.join(PIPE, 'src'))
    from common import variant_output_dir
    return os.path.join(PIPE, 'output', variant_output_dir(variant))


def run_variant(variant, stages):
    """串行跑一个变体的若干阶段，返回 (ok, 每阶段用时)。"""
    vdir = variant_dir(variant)
    os.makedirs(vdir, exist_ok=True)
    vlog = os.path.join(vdir, 'nc_pipeline.log')
    timings = []
    ok = True
    with open(vlog, 'a', encoding='utf-8') as f:
        f.write(f'\n===== {variant} START {datetime.datetime.now()} =====\n')
        for script in stages:
            t0 = time.time()
            rc = subprocess.call(
                [PY, '-u', os.path.join('src', script),
                 '--config', os.path.join('configs', variant + '.yaml')],
                cwd=PIPE, env=child_env(), stdout=f, stderr=subprocess.STDOUT)
            dt = (time.time() - t0) / 60
            timings.append(f'{script}:{rc}({dt:.1f}m)')
            f.write(f'>>> {variant} {script} EXIT={rc} ({dt:.2f} min)\n')
            if rc != 0:
                f.write(f'!!! {variant} FAILED at {script}\n')
                ok = False
                break
    return ok, timings


def run_group(d2):
    """跑一个 delta^2 组：10 成员并行训练 -> 05_ensemble -> 04_energy_dep。"""
    group = f'nc_d2_{d2}'
    members = [f'{group}_s{i:02d}' for i in range(1, N_SEEDS + 1)]
    ens = f'{group}_ens'

    index(f'--- GROUP {d2}: 训练 {N_SEEDS} 个成员（并行 {MAX_PARALLEL}）---')
    t0 = time.time()
    results = {}

    def worker(v):
        results[v] = run_variant(v, ['01_preprocess.py', '02_train.py'])

    threads = []
    for v in members:
        th = threading.Thread(target=worker, args=(v,))
        th.start()
        threads.append(th)
        time.sleep(0.4)          # 错开启动，避开同时抢 import/CPU
    for th in threads:
        th.join()

    n_ok = sum(1 for r in results.values() if r[0])
    index(f'--- GROUP {d2}: 训练完成 {n_ok}/{N_SEEDS}'
          f'（{(time.time()-t0)/60:.1f} min）---')

    if n_ok == 0:
        index(f'!!! GROUP {d2}: 无成功成员，跳过集成')
        return False

    # 集成 + 出图（用户只需集成的曲线）
    index(f'--- GROUP {d2}: 05_ensemble + 04_energy_dep ---')
    t1 = time.time()
    ok_ens, _ = run_variant(ens, ['05_ensemble.py', '04_energy_dep.py'])
    index(f'--- GROUP {d2}: 集成 {"OK" if ok_ens else "FAILED"}'
          f'（{(time.time()-t1)/60:.1f} min）---')
    return ok_ens


def main():
    index('nc sweep 开始：raw空间 + 固定delta^2高斯NLL，仅235UALL 从零训练，'
          '10组(delta^2=1e-10..1e-1) x 10 seed')
    t_all = time.time()
    summary = []
    for d2 in DELTA2_LIST:
        ok = run_group(d2)
        summary.append((d2, ok))
    #汇总
    index('=== nc sweep 汇总 ===')
    for d2, ok in summary:
        ens_dir = variant_dir(f'nc_d2_{d2}_ens')
        has = os.path.exists(os.path.join(ens_dir, 'results'))
        index(f'  delta^2={d2:<7} 集成={"OK" if ok else "FAILED"}'
              f' results={"有" if has else "无"}  {ens_dir}')
    index(f'=== nc sweep 全部结束，总用时 {(time.time()-t_all)/60:.1f} min ===')


if __name__ == '__main__':
    main()
