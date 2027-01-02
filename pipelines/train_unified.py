"""Train compact task adapters on one frozen, benchmark-specific generator encoder."""
import argparse
from pathlib import Path
import sys


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", choices=("chebi20", "pcdes"), default="chebi20")
    parser.add_argument("--role", choices=("align", "verifier_neuro", "verifier_smiles"))
    parser.add_argument("--auto-resume", action="store_true")
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args(argv)
    root = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(root/"scripts"), str(root/"src"), str(root)]
    import unified_train
    unified_train.main(args)


if __name__ == "__main__":
    main()
