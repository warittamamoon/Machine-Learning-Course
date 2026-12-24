import subprocess
import sys

scripts = [
    "preprocess.py",
    "decision_tree.py",
    "fine_tune.py",
    "plot_result.py",
]

for script in scripts:
    print(f"\n=== Running {script} ===")
    subprocess.run([sys.executable, script], check=True)

print("\n=== ALL DONE! ===")