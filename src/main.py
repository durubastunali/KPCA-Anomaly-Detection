"""Command line entry point for the reproduction of Chapel & Friguet (2014).

Examples
--------
    python src/main.py toy
    python src/main.py train-size --reps 100
    python src/main.py benchmark --reps 100 --n-jobs -1
    python src/main.py benchmark --datasets banana thyroid --reps 10
    python src/main.py all --reps 20 --n-jobs -1
"""

import argparse
import json
from pathlib import Path

from kpca_ad import experiments
from kpca_ad.datasets import TRAIN_SIZES

ROOT = Path(__file__).resolve().parents[1]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("experiment", choices=["toy", "train-size", "benchmark", "all"])
    parser.add_argument("--reps", type=int, default=100, help="repetitions (paper: 100)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--n-jobs", type=int, default=1, help="parallel repetitions (-1 = all cores)")
    parser.add_argument("--datasets", nargs="+", choices=list(TRAIN_SIZES), default=None)
    parser.add_argument("--nu-step", type=float, default=0.01,
                        help="step of the one-class SVM nu grid (paper: 0.01)")
    parser.add_argument("--no-ocsvm", action="store_true", help="skip the (slow) one-class SVM baseline")
    parser.add_argument("--out", type=Path, default=ROOT / "results")
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)

    if args.experiment in ("toy", "all"):
        summary = experiments.run_toy(args.out, seed=args.seed)
        print("Toy example (Fig. 1):", json.dumps(summary, indent=2))

    if args.experiment in ("train-size", "all"):
        rows = experiments.run_train_size(args.out, reps=args.reps, seed=args.seed, n_jobs=args.n_jobs)
        print("Training-set size (Table 3 / Fig. 2):")
        for r in rows:
            print(f"  n={r['n']:4d}  AUC={100 * r['auc']:.2f}%")

    if args.experiment in ("benchmark", "all"):
        n_steps = int(round(1 / args.nu_step))
        nus = tuple(round(i * args.nu_step, 6) for i in range(1, n_steps + 1))
        _, report = experiments.run_benchmark(args.out, datasets=args.datasets, reps=args.reps, seed=args.seed,
                                              n_jobs=args.n_jobs, nus=nus, with_ocsvm=not args.no_ocsvm)
        print(report)

    print(f"Results written to {args.out}")


if __name__ == "__main__":
    main()
