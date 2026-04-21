# main.py

import argparse

# -------------------------------
# Benchmark Modules
# -------------------------------

from benchmarks.format_benchmarks import run_all_format_benchmarks
from benchmarks.operation_benchmarks import run_all_operation_benchmarks
from benchmarks.solver_benchmarks import run_all_solver_benchmarks
from benchmarks.graph_benchmarks import run_all_graph_benchmarks
from benchmarks.comparison_scipy import run_all_comparisons


# -------------------------------
# Runner Functions
# -------------------------------

def run_all():
    """
    Run entire benchmark suite
    """
    print("\n==============================")
    print("RUNNING FULL SPARSE PROJECT")
    print("==============================\n")

    run_all_format_benchmarks()
    run_all_operation_benchmarks()
    run_all_solver_benchmarks()
    run_all_graph_benchmarks()
    run_all_comparisons()

    print("\n==============================")
    print("ALL BENCHMARKS COMPLETED")
    print("==============================\n")


def run_formats():
    print("\n=== FORMAT BENCHMARKS ===")
    run_all_format_benchmarks()


def run_operations():
    print("\n=== OPERATION BENCHMARKS ===")
    run_all_operation_benchmarks()


def run_solvers():
    print("\n=== SOLVER BENCHMARKS ===")
    run_all_solver_benchmarks()


def run_graph():
    print("\n=== GRAPH BENCHMARKS ===")
    run_all_graph_benchmarks()


def run_scipy():
    print("\n=== SCIPY COMPARISON ===")
    run_all_comparisons()


# -------------------------------
# CLI Interface
# -------------------------------

def parse_args():
    parser = argparse.ArgumentParser(
        description="Sparse Matrix Project Benchmark Runner"
    )

    parser.add_argument(
        "--mode",
        type=str,
        default="all",
        choices=[
            "all",
            "formats",
            "operations",
            "solvers",
            "graph",
            "scipy"
        ],
        help="Which benchmark suite to run"
    )

    return parser.parse_args()


# -------------------------------
# Main Entry
# -------------------------------

def main():
    args = parse_args()

    mode = args.mode.lower()

    if mode == "all":
        run_all()
    elif mode == "formats":
        run_formats()
    elif mode == "operations":
        run_operations()
    elif mode == "solvers":
        run_solvers()
    elif mode == "graph":
        run_graph()
    elif mode == "scipy":
        run_scipy()
    else:
        raise ValueError(f"Unknown mode: {mode}")


# -------------------------------
# Entry Point
# -------------------------------

if __name__ == "__main__":
    main()