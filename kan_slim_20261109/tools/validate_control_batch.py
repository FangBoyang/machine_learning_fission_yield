"""Validate a prepared/running/completed control batch without restarting it."""
from pathlib import Path
import argparse
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'pipeline/src'))
from interpretability.control_validation import validate_batch
from interpretability.audit import write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--preparation', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    output = Path(args.output)
    if output.exists():
        raise FileExistsError(output)
    result = validate_batch(args.preparation)
    write_json(output, result)
    print(f"Verified {result['n_verified']} contracts; {result['n_completed']} completed checkpoints; {output}")


if __name__ == '__main__':
    main()
