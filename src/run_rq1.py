"""Run all 30 RQ1 CNN trainings ({baseline, resnet50} x k x seed); skips runs whose result JSON exists.
    python src/run_rq1.py            # logs to logs/rq1/<exp>.log
"""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
(ROOT / "logs" / "rq1").mkdir(parents=True, exist_ok=True)
for k in ("5", "10", "20", "50", "all"):
    for model in ("resnet50", "baseline"):
        for seed in (0, 1, 2):
            exp = f"rq1_{model}_k{k}_s{seed}"
            if (ROOT / "results" / f"{exp}.json").exists():
                print("skip", exp, flush=True)
                continue
            with open(ROOT / "logs" / "rq1" / f"{exp}.log", "w") as log:
                r = subprocess.run([sys.executable, "src/train.py", "--model", model, "--k", k, "--seed", str(seed)],
                                   cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
            print(exp, "ok" if r.returncode == 0 else f"FAILED ({r.returncode})",
                  (ROOT / "logs" / "rq1" / f"{exp}.log").read_text().strip().splitlines()[-1], flush=True)
