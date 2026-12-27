"""Run a local example without calling an agent or network service."""
from datetime import datetime, timezone
from pathlib import Path
import json
import shutil
import subprocess
import sys
import uuid

root = Path(__file__).resolve().parents[1]
stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
output = root / "runs" / ("smoke-" + stamp + "-" + uuid.uuid4().hex[:6])
output.mkdir(parents=True)
shutil.copyfile(root / "examples" / "mug.py", output / "generator.py")
subprocess.run([sys.executable, str(root / "worker.py"), str(output), "3"], check=True)
report = json.loads((output / "feedback.json").read_text(encoding="utf8"))
print(f"{report['passed']}/{report['total']} passed: {output}")
raise SystemExit(0 if report["passed"] == report["total"] else 1)
