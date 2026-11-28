
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent


def run_step(name, args):

    print("\n" + "=" * 60, flush=True)
    print(name, flush=True)
    print("=" * 60, flush=True)

    subprocess.run(
        [sys.executable, *args],
        cwd=ROOT,
        check=True
    )


def main():

    steps = [
        (
            "1. Environment check",
            ["-m", "pip", "check"]
        ),
        (
            "2. DGL GAT baseline",
            ["-m", "experiments.run_baseline"]
        ),
        (
            "3. Manual single-head GAT",
            ["-m", "experiments.run_manual"]
        ),
        (
            "4. Manual multi-head GAT",
            ["-m", "experiments.run_multihead"]
        ),
        (
            "5. Automated tests",
            ["-m", "pytest", "tests/", "-v", "-s"]
        ),
        (
            "6. Cora dataset preparation",
            ["-m", "experiments.prepare_cora"]
        ),
        (
            "7. Ablation experiments",
            ["-m", "experiments.run_ablation"]
        ),
        (
            "8. Visualization",
            ["-m", "experiments.visualize"]
        )
    ]

    for name, args in steps:
        run_step(name, args)

    print("\nAll experiment stages completed.")


if __name__ == "__main__":
    main()
