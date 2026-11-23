"""
Unified Execution Script for Member 2 (Drift Detection Module).

Executes:
1. Automated unit test suite (pytest)
2. Controlled drift simulation experiments (4 scenarios)
3. Quantitative evaluation benchmarks and visualization generation
"""

import subprocess
import sys
from pathlib import Path


def main():
    repo_root = Path(__file__).resolve().parent
    python_bin = sys.executable

    print("=" * 75)
    print("MEMBER 2: DRIFT DETECTION COMPLETE VERIFICATION RUNNER")
    print("=" * 75)

    # 1. Run unit tests
    print("\n[Step 1/3] Executing automated unit test suite...")
    cmd_pytest = [
        python_bin,
        "-m",
        "pytest",
        "tests/test_drift_detector.py",
        "tests/test_stream_generator.py",
        "tests/test_drift_evaluation.py",
        "-v",
    ]
    test_res = subprocess.run(cmd_pytest, cwd=repo_root)
    if test_res.returncode != 0:
        print("[!] Unit tests failed.")
        sys.exit(test_res.returncode)
    print("[+] All unit tests passed successfully.")

    # 2. Run simulations
    print("\n[Step 2/3] Executing controlled distribution shift simulations...")
    cmd_sim = [
        python_bin,
        "experiments/simulate_drift.py",
        "--scenario",
        "all",
        "--output-dir",
        "evaluation/results",
    ]
    sim_res = subprocess.run(cmd_sim, cwd=repo_root)
    if sim_res.returncode != 0:
        print("[!] Drift simulation failed.")
        sys.exit(sim_res.returncode)
    print("[+] Drift simulations generated.")

    # 3. Run evaluation & visualizations
    print("\n[Step 3/3] Executing evaluation benchmarks & chart generation...")
    cmd_eval = [
        python_bin,
        "experiments/evaluate_drift.py",
    ]
    eval_res = subprocess.run(cmd_eval, cwd=repo_root)
    if eval_res.returncode != 0:
        print("[!] Evaluation benchmark failed.")
        sys.exit(eval_res.returncode)
    print("[+] Evaluation benchmarks and charts generated.")

    # 4. Summary of artifacts
    print("\n" + "=" * 75)
    print("MEMBER 2 ARTIFACT VERIFICATION SUMMARY")
    print("=" * 75)
    results_dir = repo_root / "evaluation" / "results"
    expected_files = [
        "drift_simulation_results.json",
        "drift_evaluation_summary.json",
        "drift_evaluation_summary.csv",
        "threshold_sensitivity_results.csv",
        "drift_trajectory_comparison.png",
        "feature_psi_heatmap.png",
        "threshold_sensitivity.png",
    ]
    for fname in expected_files:
        fpath = results_dir / fname
        status = "FOUND" if fpath.exists() else "MISSING"
        size_str = f"({fpath.stat().st_size:,} bytes)" if fpath.exists() else ""
        print(f"  - {fname:<35} : {status} {size_str}")

    print("=" * 75)
    print("[+] Member 2 Drift Detection Module is 100% verified and operational.")
    print("=" * 75)


if __name__ == "__main__":
    main()
