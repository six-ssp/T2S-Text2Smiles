"""T2S research commands. Run a command with --help for its protocol."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
RECIPES = ROOT / "configs" / "mainline"


def parser(description, *, benchmark=False, recipe=None, train=False, evaluate=False):
    cli = argparse.ArgumentParser(description=description, allow_abbrev=False)
    if benchmark:
        cli.add_argument("--benchmark", choices=("chebi20", "pcdes"), required=True,
                         help="Select the ChEBI-20 or supervised PCDes branch")
    if recipe:
        cli.set_defaults(recipe=recipe)
        cli.add_argument("--config", type=Path, default=RECIPES / (recipe + ".yaml"),
                         help=f"Check the locked recipe (default: configs/mainline/{recipe}.yaml)")
    modes = cli.add_mutually_exclusive_group(required=evaluate)
    modes.add_argument("--smoke-test", action="store_true", help="Run offline on synthetic CPU inputs")
    if train:
        modes.add_argument("--auto-resume", action="store_true", help="Resume each available training state")
        modes.add_argument("--resume", type=Path, help="Resume a specific training checkpoint")
    if evaluate:
        modes.add_argument("--validate", action="store_true", help="Select on validation and print the policy SHA-256")
        modes.add_argument("--locked", metavar="SHA256", help="Evaluate with the sealed validation policy")
    return cli


def resume(args):
    if args.resume:
        return ["--resume", str(args.resume.absolute())]
    return ["--auto-resume"] if args.auto_resume else []


def run(args, steps):
    """Isolate script imports and logs. Only validation emits a digest on stdout."""
    from scripts import mainline_backend as backend

    if hasattr(args, "config"):
        backend.check_config(args.recipe, args.config)
    env = os.environ.copy()
    paths = [str(ROOT / "src"), str(ROOT / "scripts"), str(ROOT)]
    if env.get("PYTHONPATH"):
        paths.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(paths)
    env["PYTHONUNBUFFERED"] = "1"
    if args.smoke_test:
        env.update(CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
        env.pop("WORK_ROOT", None)
    else:
        root = Path(env.get("WORK_ROOT", ""))
        if root != backend.WORKSPACE or not root.is_dir() or root.resolve() != root:
            raise SystemExit("Set WORK_ROOT to the provisioned production volume; see docs/REPRODUCIBILITY.md")
        logs = root / "logs"
        logs.mkdir(exist_ok=True)
        if getattr(args, "locked", None) and backend.check_seal(root, args.benchmark) != args.locked:
            raise SystemExit("Requested SHA-256 differs from the validation lock")

    for task, flags in steps:
        script = ROOT / "scripts" / (backend.PROGRAMS[task] + ".py")
        if not script.is_file():
            raise FileNotFoundError(script)
        if args.smoke_test:
            flags = ["--smoke-test"]
        cmd = [sys.executable, str(script), *flags]
        print(f"Running {task} ...", file=sys.stderr)
        with (tempfile.TemporaryFile(dir=ROOT) if args.smoke_test else (logs / (task + ".log")).open("ab")) as log:
            status = subprocess.run(cmd, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
            if status.returncode:
                if args.smoke_test:
                    log.seek(0)
                    print(log.read().decode(errors="replace"), file=sys.stderr)
                else:
                    print(f"See {log.name}", file=sys.stderr)
                raise SystemExit(status.returncode)
        if task == "backbone" and not args.smoke_test:
            backend.check_backbone(root)
    if getattr(args, "validate", False):
        print(backend.check_seal(root, args.benchmark))
    elif getattr(args, "locked", None):
        digest = backend.check_seal(root, args.benchmark, metrics=True)
        print(f"Metrics SHA-256: {digest}", file=sys.stderr)
    else:
        print("Completed.", file=sys.stderr)


if __name__ == "__main__":
    help_page = argparse.ArgumentParser(
        description=__doc__,
        epilog="Commands: prepare_corpus, train_vae, train_align, train_generator, train_verifier, evaluate",
    )
    help_page.parse_args()
    help_page.print_help()
