import argparse, json, subprocess, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def call(*args):
    print("+", *args, flush=True)
    return subprocess.run([sys.executable, *map(str, args)], shell=False).returncode


def bounded(lo, hi):
    def parse(text):
        value = int(text)
        if not lo <= value <= hi:
            raise argparse.ArgumentTypeError(f"must be {lo}..{hi}")
        return value
    return parse


def run_round(out, tag, feedback, count):
    plan, run = out / f"plan-{tag}.json", out / f"run-{tag}"
    agent = [HERE / "glaze_agent.py", feedback, plan]
    if feedback != "initial":
        agent += ["--count", count]
    if call(*agent) != 0 or not plan.is_file():
        raise RuntimeError(f"glaze_agent failed in round {tag}")
    code = call(HERE / "glaze_run.py", run, plan)
    fb = run / "feedback.json"
    if not fb.is_file():
        raise RuntimeError(f"glaze_run produced no feedback in round {tag} (exit {code})")
    data = json.loads(fb.read_text(encoding="utf-8"))
    return fb, data, code


def converged(data, count, code):
    return (code == 0 and data["total"] == count and data["passed"] == count
            and data["rendered"] == count and not data["flat"] and not data["failures"])


def main():
    ap = argparse.ArgumentParser(description="Local bounded glaze agent loop")
    ap.add_argument("outdir", type=Path)
    ap.add_argument("--count", type=bounded(12, 100), default=24)
    ap.add_argument("--rounds", type=bounded(1, 4), default=2)
    args = ap.parse_args()
    out = Path.cwd() / args.outdir
    if not (Path.cwd() / "ref" / "records.json").is_file():
        sys.exit("ref/records.json missing in current directory")
    out.mkdir(parents=True, exist_ok=False)
    log, ok = [], False
    try:
        fb, data, code = run_round(out, "pilot", "initial", 6)
        log.append({"round": "pilot", "passed": data["passed"], "total": data["total"],
                    "rendered": data["rendered"], "flat": len(data["flat"]), "feedback": str(fb)})
        for r in range(1, args.rounds + 1):
            fb, data, code = run_round(out, r, fb, args.count)
            ok = converged(data, args.count, code)
            log.append({"round": r, "passed": data["passed"], "total": data["total"],
                        "rendered": data["rendered"], "flat": len(data["flat"]),
                        "failures": len(data["failures"]), "converged": ok,
                        "feedback": str(fb), "overview": str(fb.parent / "overview.jpg")})
            print(f"round {r}: {data['passed']}/{data['total']} passed, "
                  f"{data['rendered']} rendered, {len(data['flat'])} flat", flush=True)
            if ok:
                break
    except Exception as error:
        log.append({"error": f"{type(error).__name__}: {error}"})
        print("ERROR", error, file=sys.stderr)
    with (out / "loop.json").open("x", encoding="utf-8") as stream:
        json.dump({"count": args.count, "rounds": args.rounds, "converged": ok,
                   "log": log}, stream, indent=2)
    print(("CONVERGED" if ok else "NOT CONVERGED"), "->", out / "loop.json")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
