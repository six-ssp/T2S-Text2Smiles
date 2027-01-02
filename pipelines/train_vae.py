"""Stage 1: train PerceiverChemVAE-XL and estimate molecular posterior statistics."""
from pathlib import Path
import sys

if not __package__:  # Also support direct invocation from a checkout.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pipelines as cli


def main(argv=None):
    parser = cli.parser(__doc__, recipe="corpus_and_vae", train=True)
    args = parser.parse_args(argv)
    cli.run(args, [("vae", cli.resume(args))])


if __name__ == "__main__":
    main()
