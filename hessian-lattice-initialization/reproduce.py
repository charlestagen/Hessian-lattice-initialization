"""Run all experiments into a separate folder, then produce charts and metrics."""
from pathlib import Path
import argparse
import subprocess
import sys

ROOT = Path(__file__).resolve().parent

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT/"results"/"reproduced")
    parser.add_argument("--archived", action="store_true", help="Only regenerate figures from archived CSVs.")
    parser.add_argument("--figures", type=Path, help="Figure and summary output directory.")
    args = parser.parse_args()
    output = args.output.resolve()
    archive = ROOT / "results" / "archived"
    if args.archived:
        output = archive
    else:
        if output == archive:
            parser.error("Refusing to overwrite archived results.")
        output.mkdir(parents=True, exist_ok=True)
        for script in ["experiment.py", "validation.py", "boundary.py"]:
            print(f"Running {script} in {output}", flush=True)
            subprocess.run([sys.executable, str(ROOT/"src"/script)], cwd=output, check=True)
    figures = args.figures.resolve() if args.figures else (ROOT/"figures" if args.archived else output/"figures")
    subprocess.run([sys.executable, str(ROOT/"src"/"analyze.py"), str(output), str(figures)], check=True)
    if not args.archived:
        subprocess.run([sys.executable, str(ROOT/"src"/"compare.py"), str(archive), str(output)], check=True)

if __name__ == "__main__":
    main()
