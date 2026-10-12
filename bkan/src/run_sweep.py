# -*- coding: utf-8 -*-
"""
bkan/src/run_sweep.py — 串行跑多个变体的离线跑批器（无人值守）

为什么是 Python 而不是 .sh：
  本跑批要**脱离 agent/CLI 会话**启动（否则会话一关就被杀）。用 WMI/CIM 创建进程时，
  命令行里嵌 bash 的引号/路径极易出错；直接 `python.exe run_sweep.py` 最稳，
  而且日志完全由本脚本写文件，不依赖 shell 重定向。

每个变体依次跑：01_preprocess → 02_train → 03_plots → 04_uq
  - 02 恒带 `--resume`：上次被中断就从 `bkan_latest_<variant>.pth` 续训；
    若已跑满 train.epochs 则直接跳过（02 内部会打印 [skip]），不会重训。
  - 任一阶段失败，记录 rc 并跳到下一个变体（不中断整批）。
  - 所有阶段输出落在 bkan/output/<variant>/<stage>.log；
    总索引落在 bkan/output/_sweep/sweep.log（带时间戳，用于事后追溯）。

用法：
    python -u bkan/src/run_sweep.py                       # 读 configs/sweep_list.txt
    python -u bkan/src/run_sweep.py --configs a.yaml b.yaml
    python -u bkan/src/run_sweep.py --list configs/xxx.txt
"""

import os
import sys
import time
import argparse
import subprocess
import threading
import concurrent.futures
from datetime import datetime

# 脱离会话启动时本进程可能没有控制台 -> sys.stdout/stderr 为 None，print 会炸
if sys.stdout is None:
    sys.stdout = open(os.devnull, 'w')
if sys.stderr is None:
    sys.stderr = open(os.devnull, 'w')

# 让子进程的 stdout（重定向到日志文件）按 UTF-8 写，否则 Windows 默认 GBK 会乱码
os.environ.setdefault('PYTHONIOENCODING', 'utf-8')


def _unthrottle():
    """
    Windows 计划任务**默认以优先级 7（BelowNormal）**启动任务，本进程及其拉起的
    训练子进程会一起被降级 —— 实测 CPU 份额从 1.4 核掉到 0.27 核，单轮耗时从 6 s
    涨到 14 s（机器根本不忙，负载仅 11%）。这里主动提到 Normal，子进程会继承。

    只改优先级类别，不动任何系统设置。
    """
    if os.name != 'nt':
        return None
    try:
        import ctypes
        NORMAL_PRIORITY_CLASS = 0x00000020
        k32 = ctypes.windll.kernel32
        k32.SetPriorityClass(k32.GetCurrentProcess(), NORMAL_PRIORITY_CLASS)
        return 'Normal'
    except Exception as e:      # 提权失败不影响跑批，只是会慢
        return f'failed ({e!r})'


sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data import load_config, get_variant, BKAN_ROOT, PROJECT_ROOT   # noqa: E402

STAGES = ['01_preprocess', '02_train', '03_plots', '04_uq']
RESUME_STAGES = {'02_train'}

_LOG_LOCK = threading.Lock()          # 并发时保护共享索引日志


def _child_env(threads):
    """
    给子进程设 BLAS/OMP 线程上限。

    为什么必须设：单个训练在快状态下要吃 ~2 核，torch 默认开 14 线程；N 路并行就是
    14N 个线程挤 20 个逻辑核（6 路 = 84 线程），上下文切换会把收益吃光。
    实测 6 路并行（每进程 OMP=3）扩展效率 0.75。
    """
    env = os.environ.copy()
    env['PYTHONIOENCODING'] = 'utf-8'
    if threads and threads > 0:
        for k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS',
                  'NUMEXPR_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
            env[k] = str(threads)
    return env


def _ts():
    return datetime.now().strftime('%Y-%m-%d %H:%M:%S')


def _log(fp, msg, tag=None):
    prefix = f"[{tag}] " if tag else ""
    line = f"[{_ts()}] {prefix}{msg}"
    with _LOG_LOCK:
        print(line, flush=True)
        fp.write(line + "\n")
        fp.flush()


def run_one(cfg_rel, index_fp, threads=0):
    cfg_abs = cfg_rel if os.path.isabs(cfg_rel) else os.path.join(PROJECT_ROOT, cfg_rel)
    if not os.path.exists(cfg_abs):
        _log(index_fp, f"SKIP 配置不存在: {cfg_abs}")
        return False

    try:
        cfg = load_config(cfg_abs)
        variant = get_variant(cfg)
    except Exception as e:
        _log(index_fp, f"SKIP 配置读取失败 {cfg_rel}: {e!r}")
        return False

    outdir = os.path.join(BKAN_ROOT, 'output', variant)
    os.makedirs(outdir, exist_ok=True)
    env = _child_env(threads)
    _log(index_fp, f"START variant={variant}  cfg={cfg_rel}  "
                   f"noise={cfg.get('noise', {}).get('mode', 'none')}  "
                   f"arch={cfg['model']['hidden_layers']} M={cfg['model']['num_inducing']}",
         tag=variant)

    t_variant = time.time()
    ok = True
    for st in STAGES:
        cmd = [sys.executable, '-u', os.path.join(BKAN_ROOT, 'src', f'{st}.py'),
               '--config', cfg_abs]
        if st in RESUME_STAGES:
            cmd.append('--resume')
        logp = os.path.join(outdir, f'{st}.log')
        t0 = time.time()
        with open(logp, 'a', encoding='utf-8', errors='replace') as lf:
            lf.write(f"\n\n########## {st} @ {_ts()}  cmd={' '.join(cmd)}\n")
            lf.flush()
            rc = subprocess.run(cmd, cwd=PROJECT_ROOT, stdout=lf,
                                stderr=subprocess.STDOUT, env=env).returncode
        dt = time.time() - t0
        _log(index_fp, f"{st}  rc={rc}  {dt/60:.1f} min", tag=variant)
        if rc != 0:
            _log(index_fp, f"!! {st} 失败，跳过该变体剩余阶段", tag=variant)
            ok = False
            break

    _log(index_fp, f"DONE ok={ok}  共 {(time.time()-t_variant)/60:.1f} min", tag=variant)
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--configs', nargs='*', default=None)
    ap.add_argument('--list', default=os.path.join(BKAN_ROOT, 'configs', 'sweep_list.txt'))
    ap.add_argument('--jobs', type=int, default=1, help="并发变体数（1 = 串行，保持原行为）")
    ap.add_argument('--threads', type=int, default=None,
                    help="每个子进程的 OMP/MKL 线程上限；默认 jobs==1 时不限制，否则 cpu_count//jobs")
    args = ap.parse_args()

    if args.configs:
        cfgs = list(args.configs)
    else:
        if not os.path.exists(args.list):
            raise FileNotFoundError(f"未找到配置清单: {args.list}")
        with open(args.list, 'r', encoding='utf-8') as f:
            cfgs = [ln.strip() for ln in f
                    if ln.strip() and not ln.strip().startswith('#')]

    jobs = max(1, args.jobs)
    threads = (args.threads if args.threads is not None
               else (0 if jobs == 1 else max(1, (os.cpu_count() or 4) // jobs)))

    sweep_dir = os.path.join(BKAN_ROOT, 'output', '_sweep')
    os.makedirs(sweep_dir, exist_ok=True)
    index_path = os.path.join(sweep_dir, 'sweep.log')

    with open(index_path, 'a', encoding='utf-8') as index_fp:
        prio = _unthrottle()
        _log(index_fp, f"优先级已设为: {prio}（计划任务默认 BelowNormal，实测会把训练拖慢 2 倍以上）")
        _log(index_fp, "=" * 72)
        _log(index_fp, f"跑批开始 pid={os.getpid()}  共 {len(cfgs)} 个变体  "
                       f"jobs={jobs}  线程/进程={threads or '不限'}")
        _log(index_fp, f"配置: {cfgs}")
        _log(index_fp, f"python: {sys.executable}")
        _log(index_fp, "=" * 72)
        t_all = time.time()
        n_ok = 0
        if jobs == 1 or len(cfgs) == 1:
            for c in cfgs:                      # 串行路径：与以前逐字一致
                if run_one(c, index_fp, threads):
                    n_ok += 1
        else:
            with concurrent.futures.ThreadPoolExecutor(max_workers=jobs) as ex:
                futs = {ex.submit(run_one, c, index_fp, threads): c for c in cfgs}
                for fut in concurrent.futures.as_completed(futs):
                    try:
                        if fut.result():
                            n_ok += 1
                    except Exception as e:
                        _log(index_fp, f"崩溃 {futs[fut]}: {e!r}", tag='sweep')
        _log(index_fp, "=" * 72)
        _log(index_fp, f"跑批结束  {n_ok}/{len(cfgs)} 成功  总用时 {(time.time()-t_all)/60:.1f} min")
        _log(index_fp, "ALL_DONE")
        _log(index_fp, "=" * 72)


if __name__ == '__main__':
    main()
