"""Build the shared corpus. Veto full InChIKey, connectivity block and known CID matches."""
from pathlib import Path
import sys

if not __package__:  # Also support direct invocation from a checkout.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pipelines as cli


def main(argv=None):
    parser = cli.parser(__doc__, recipe="corpus_and_vae")
    args = parser.parse_args(argv)
    cli.run(args, [("corpus", [])])


if __name__ == "__main__":
    main()
