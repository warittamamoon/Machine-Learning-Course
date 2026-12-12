import os
import subprocess
import sys
import time

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

PIPELINE_STEPS = [
    "load_data.py",
    "preprocess.py",
    "k_mean.py",
    "evaluation.py",
    "tune_kmean.py",
    "plot_result.py",
]

if __name__ == "__main__":
    start_time = time.time()
    print("=== START K-MEANS CLUSTERING PIPELINE ===\n")

    for step in PIPELINE_STEPS:
        script_path = os.path.join(BASE_DIR, step)
        print(f">>> Running: {step}")
        subprocess.run([sys.executable, script_path], check=True)
        print()

    elapsed = time.time() - start_time
    print(f"=== PIPELINE COMPLETED IN {elapsed:.2f} SECONDS ===")