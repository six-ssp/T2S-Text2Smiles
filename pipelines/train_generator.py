"""Stage 3: train DualSpaceChemGenerator-Large. ChEBI-20 includes broad pretraining; PCDes starts from its broad checkpoint."""
from pathlib import Path
import sys

if not __package__:  # Also support direct invocation from a checkout.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pipelines as cli


def main(argv=None):
    parser = cli.parser(__doc__, benchmark=True, recipe="generator_chebi20", train=True)
    args = parser.parse_args(argv)
    steps = [("enumerate_chebi20", [])] if args.benchmark == "chebi20" else []
    steps.append(("generator_" + args.benchmark, cli.resume(args)))
    cli.run(args, steps)


if __name__ == "__main__":
    main()
