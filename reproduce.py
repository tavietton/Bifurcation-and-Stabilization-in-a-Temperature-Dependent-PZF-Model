"""One-command reproduction driver.

Full run:
    python reproduce.py

Faster plot-only rerun from included numeric outputs:
    python reproduce.py --figures-only

Independent adaptive-solver validation can be omitted with --skip-independent.
"""
from __future__ import annotations
import argparse, subprocess, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent

def run(script, *args):
    cmd=[sys.executable, str(ROOT/script), *map(str,args)]
    print("\n+", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=ROOT, check=True)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--figures-only", action="store_true", help="regenerate figures/tables from included outputs")
    ap.add_argument("--skip-independent", action="store_true", help="skip the slower DOP853 independent validation")
    args=ap.parse_args()
    if not args.figures_only:
        run("run_all.py")
        run("sobol.py")
        run("convergence.py")
        run("diagnostics.py")
        if not args.skip_independent:
            run("independent_validation.py", "--output", "outputs/independent_validation.json")
    run("make_figures.py")
    run("schematic.py")
    print("\nReproduction complete. Outputs are in outputs/.")

if __name__ == "__main__":
    main()
