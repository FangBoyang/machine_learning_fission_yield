"""Analyze a completed scratch batch after checking its actual pairing contract."""
from pathlib import Path
import argparse
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'pipeline/src'))
from interpretability.audit import write_json
from interpretability.control_validation import validate_batch
from interpretability.runner import execute
from interpretability.training_trajectories import analyze_histories
from interpretability.shared_support import execute as analyze_shared_support


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--preparation', required=True)
    parser.add_argument('--run-id', required=True)
    parser.add_argument('--allow-partial', action='store_true', help='Explicit interim analysis; no six-seed conclusion')
    args = parser.parse_args()
    if Path(args.run_id).name != args.run_id or any(c in args.run_id for c in '/\\:'):
        raise ValueError('run-id must be one folder name')
    contract = validate_batch(args.preparation)
    if contract['n_completed'] != contract['n_verified'] and not args.allow_partial:
        raise RuntimeError(f"Batch still incomplete: {contract['n_completed']}/{contract['n_verified']}; training was not restarted")
    models = [m for m in contract['models'] if m['training_complete']]
    if not models:
        raise RuntimeError('No completed controls to analyze')
    # The runner creates its own immutable output directory; store preparation
    # evidence under a separate fresh directory, then copy proof into the result.
    evidence = ROOT/'pipeline/output/interpretability'/(args.run_id+'_contract')
    evidence.mkdir(parents=True, exist_ok=False)
    write_json(evidence/'validation.json', contract)
    import yaml
    config = dict(inherit=str(ROOT/'pipeline/configs/interpretability/quantitative.yaml'),
        models=dict(ids=[name for m in models for name in (m['source_variant'], m['variant'])]),
        structure=dict(enabled=False), interventions=dict(enabled=False), transfer_controls=dict(prepare=False))
    config_path = evidence/'analysis.yaml'
    config_path.write_text(yaml.safe_dump(config, allow_unicode=True), encoding='utf-8')
    output = execute(config_path, args.run_id)
    write_json(output/'matched_control_contract.json', contract)
    completion = dict(status='running', n_pairs=len(models), full_batch=contract['n_completed']==contract['n_verified'],
                      physical_analysis='complete', training_trajectories='pending', shared_support='pending')
    write_json(output/'comparison_completion.json', completion)
    try:
        analyze_histories(ROOT, contract, output/'training_trajectories')
        completion['training_trajectories']='complete'
        write_json(output/'comparison_completion.json', completion)
        analyze_shared_support(output, output/'shared_support')
        completion.update(status='complete',shared_support='complete')
        write_json(output/'comparison_completion.json', completion)
    except Exception as exc:
        completion.update(status='failed',error=str(exc))
        write_json(output/'comparison_completion.json', completion)
        raise
    print(f"Matched analysis complete ({len(models)} scratch/transfer pairs): {output}")


if __name__ == '__main__':
    main()
