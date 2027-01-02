"""Select a validation policy or evaluate a held-out panel under its SHA-256 lock."""
import re
from pathlib import Path
import sys

if not __package__:  # Also support direct invocation from a checkout.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pipelines as cli


def main(argv=None):
    parser = cli.parser(__doc__, benchmark=True, evaluate=True)
    args = parser.parse_args(argv)
    if args.locked is not None:
        if not re.fullmatch("[0-9a-fA-F]{64}", args.locked):
            parser.error("--locked requires the 64 hexadecimal digits printed by --validate")
        args.locked = args.locked.lower()
    flags = ["--locked", args.locked] if args.locked else ["--validate"]
    cli.run(args, [("evaluate_" + args.benchmark, flags)])


if __name__ == "__main__":
    main()
