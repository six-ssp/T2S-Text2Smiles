"""One local poller. Use with dashboard_server.py --no-remote (not --write-snapshot)."""
import argparse
import json
import subprocess
import time

from dashboard_server import ARTIFACTS, REMOTE, fetch_remote, now, parse_remote


def snapshot(kernel=False):
    if not kernel:
        return fetch_remote(snapshot=True)
    # Out-of-band read-only telemetry if a legacy dashboard or transfer owns SSH.
    code = f"print(__import__('subprocess').getoutput({REMOTE!r}))\n"
    proc = subprocess.run(["wsl", "-e", "bash", "-lc",
                           'exec "$HOME/miniconda3/bin/colab" exec -s colab --timeout 5'],
                          input=code, encoding="utf8", errors="replace", timeout=20,
                          capture_output=True, check=True)
    return parse_remote(proc.stdout)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kernel", action="store_true", help="Use Colab CLI without opening SSH")
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()
    if args.smoke_test:
        assert "__ROWS__" in REMOTE and "__TAIL__" in REMOTE
        return
    while True:
        try:
            data = snapshot(args.kernel)
            if data is not None:
                tmp = ARTIFACTS / "live_colab.json.tmp"
                tmp.write_text(json.dumps(data, allow_nan=False), encoding="utf8")
                tmp.replace(ARTIFACTS / "live_colab.json")
                print(now(), data["tmux"], data["gpu"]["memory_used_mib"],
                      str(data["tail"][-1:])[:600], flush=True)
                if not data["tmux"] and data["tail"] and data["tail"][-1].startswith("[tmux] exit="):
                    break
        except (OSError, ValueError, subprocess.SubprocessError, RuntimeError) as exc:
            if args.once:
                raise
            print(now(), str(exc)[:120], flush=True)
        if args.once:
            break
        time.sleep(45)


if __name__ == "__main__":
    main()
