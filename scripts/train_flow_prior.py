"""Train the cached M3B flow with frozen chemical endpoint supervision."""
import sys

if "--v3" in sys.argv:
    from m6_priors import main
else:
    from stage3 import main

if __name__ == "__main__":
    main("flow_prior")
