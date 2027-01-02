"""Stage 4: mine both out-of-fold banks and fit matched neuro-symbolic and SMILES-only cross-encoders."""
from pathlib import Path
import sys

if not __package__:  # Also support direct invocation from a checkout.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pipelines as cli


def main(argv=None):
    from scripts.mainline_backend import ARMS

    parser = cli.parser(__doc__, benchmark=True, recipe="verifier", train=True)
    part = parser.add_mutually_exclusive_group()
    part.add_argument("--mine", choices=("A", "B"), help="Mine just one held-out fold")
    part.add_argument("--arm", choices=("rdkit", "smiles"), help="Fit just one arm from sealed banks")
    args = parser.parse_args(argv)
    if args.resume and not args.arm:
        parser.error("--resume needs --arm; use --auto-resume for the suite")
    task = "verifier_" + args.benchmark
    if args.smoke_test:
        if args.mine or args.arm:
            parser.error("The smoke test exercises both arms together")
        return cli.run(args, [(task, [])])

    steps = []
    if not args.arm:
        for fold in ([args.mine] if args.mine else ["A", "B"]):
            steps.append((task, ["--mine", fold, *cli.resume(args)]))
    if not args.mine:
        for arm in ([args.arm] if args.arm else ["rdkit", "smiles"]):
            steps.append((task, ["--arm", ARMS[args.benchmark][arm], *cli.resume(args)]))
    cli.run(args, steps)


if __name__ == "__main__":
    main()
