"""
Unified Execution Script for Member 2 (Drift Detection Module).

Executes:
1. Automated unit test suite (pytest - 44 tests)
2. Controlled drift simulation experiments (4 scenarios)
3. Quantitative evaluation benchmarks and visualization generation
4. PhiUSIIL real-dataset drift validation workflow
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
    print("\n[Step 1/4] Executing automated unit test suite...")
    cmd_pytest = [
        python_bin,
        "-m",
        "pytest",
        "tests/",
        "-v",
    ]
    test_res = subprocess.run(cmd_pytest, cwd=repo_root)
    if test_res.returncode != 0:
        print("[!] Unit tests failed.")
        sys.exit(test_res.returncode)
    print("[+] All unit tests passed successfully.")

    # 2. Run simulations
    print("\n[Step 2/4] Executing controlled distribution shift simulations...")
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
    print("\n[Step 3/4] Executing evaluation benchmarks & chart generation...")
    cmd_eval = [
        python_bin,
        "experiments/evaluate_drift.py",
    ]
    eval_res = subprocess.run(cmd_eval, cwd=repo_root)
    if eval_res.returncode != 0:
        print("[!] Evaluation benchmark failed.")
        sys.exit(eval_res.returncode)
    print("[+] Evaluation benchmarks and charts generated.")

    # 4. Run PhiUSIIL validation workflow
    print("\n[Step 4/4] Executing PhiUSIIL dataset validation workflow...")
    cmd_phiusiil = [
        python_bin,
        "experiments/validate_phiusiil_drift.py",
    ]
    phi_res = subprocess.run(cmd_phiusiil, cwd=repo_root)
    if phi_res.returncode != 0:
        print("[!] PhiUSIIL validation script failed.")
        sys.exit(phi_res.returncode)
    print("[+] PhiUSIIL validation checked.")

    # 5. Summary of artifacts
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
        "phiusiil_validation_status.json",
    ]
    for fname in expected_files:
        fpath = results_dir / fname
        status = "FOUND" if fpath.exists() else "MISSING"
        size_str = f"({fpath.stat().st_size:,} bytes)" if fpath.exists() else ""
        print(f"  - {fname:<35} : {status} {size_str}")

    print("=" * 75)
    missing = [name for name in expected_files if not (results_dir / name).exists()]
    if missing:
        print(f"[!] Run finished, but {len(missing)} expected file(s) are missing: {', '.join(missing)}")
    else:
        print("[+] Run finished; all expected files are present.")
    print("=" * 75)


if __name__ == "__main__":
    main()
