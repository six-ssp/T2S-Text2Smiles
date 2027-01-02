"""Select a validation-only ranking policy or evaluate the sealed policy once."""
import argparse
from pathlib import Path
import sys


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", choices=("chebi20", "pcdes"), default="chebi20")
    parser.add_argument("--workers", type=int, default=16)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--validate", action="store_true")
    mode.add_argument("--locked", metavar="SHA256")
    mode.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args(argv)
    root = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(root/"scripts"), str(root/"src"), str(root)]
    if args.locked:
        import unified_heldout
        return unified_heldout.main(args)
    import unified_eval
    unified_eval.main(args)


if __name__ == "__main__":
    main()
