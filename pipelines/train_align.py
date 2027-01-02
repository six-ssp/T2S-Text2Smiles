"""Stage 2: align BiomedBERT-large with frozen molecular features in both directions."""
from pathlib import Path
import sys

if not __package__:  # Also support direct invocation from a checkout.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pipelines as cli


def main(argv=None):
    parser = cli.parser(__doc__, benchmark=True, recipe="corpus_and_vae", train=True)
    parser.add_argument("--assess-and-cache", action="store_true",
                        help="Also assess frozen representations and export the shared training cache (chebi20)")
    args = parser.parse_args(argv)
    if args.assess_and_cache and args.benchmark != "chebi20":
        parser.error("--assess-and-cache applies only to the shared alignment")
    setup = "backbone" if args.benchmark == "chebi20" else "prepare_pcdes"
    steps = [(setup, []), ("align_" + args.benchmark, cli.resume(args))]
    if args.assess_and_cache:
        steps.append(("assess", []))
    cli.run(args, steps)


if __name__ == "__main__":
    main()
