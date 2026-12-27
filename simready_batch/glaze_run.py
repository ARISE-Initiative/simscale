import json, sys, traceback
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import compare
import glaze
import mj_batch
import mj_test

STYLES = {"speckle", "wave", "gingham", "floral", "gradient", "deco"}
COLS, TILE, PAD, LAB = 4, 265, 14, 30


def js(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    return str(value)


def dump(path, obj):
    path.write_text(json.dumps(obj, separators=(",", ":"), default=js, allow_nan=False), encoding="utf-8")


def isint(value):
    return isinstance(value, int) and not isinstance(value, bool)


def load_plan(path):
    plan = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(plan, dict) or set(plan) != {"offset", "styles", "seed", "note"}:
        raise ValueError("plan keys must be exactly offset, styles, seed, note")
    styles = plan["styles"]
    if not (isint(plan["offset"]) and isint(plan["seed"]) and isinstance(plan["note"], str)):
        raise ValueError("offset/seed must be int, note str")
    if not isinstance(styles, list) or not styles or any(
            not isinstance(s, str) or s not in STYLES for s in styles):
        raise ValueError(f"styles must be a nonempty list from {sorted(STYLES)}")
    if plan["offset"] < 0 or plan["offset"] + len(styles) > 100:
        raise ValueError("ids must stay within 0000..0099")
    return plan


def ref_records():
    data = json.loads(Path("ref/records.json").read_text(encoding="utf-8"))
    if isinstance(data, dict):
        data = data.get("records", data.get("results", []))
    data = data if isinstance(data, list) else []
    return data, {str(r.get("id")): r for r in data if isinstance(r, dict)}


def metrics(png):
    with Image.open(png) as image:
        arr = np.asarray(image.convert("RGB"), dtype=float)
    h, w = arr.shape[:2]
    crop = arr[h // 4:3 * h // 4, w // 4:3 * w // 4]
    contrast = float((crop @ [.299, .587, .114]).std() / 255)
    rg = crop[..., 0] - crop[..., 1]
    yb = .5 * (crop[..., 0] + crop[..., 1]) - crop[..., 2]
    color = float(np.hypot(rg.std(), yb.std()) + .3 * np.hypot(rg.mean(), yb.mean()))
    return {"contrast": round(contrast, 4), "colorfulness": round(color, 2),
            "flat": bool(contrast < .06 or color < 8)}


def mean(values):
    return round(float(np.mean(values)), 4) if values else None


def summarize(results, plan):
    styles = {}
    for style in dict.fromkeys(plan["styles"]):
        rs = [r for r in results if r["style"] == style]
        ms = [r for r in rs if "contrast" in r]
        styles[style] = {
            "n": len(rs), "passed": sum(r["pass"] for r in rs), "rendered": len(ms),
            "flat": sum(r["flat"] for r in ms),
            "contrast": mean([r["contrast"] for r in ms]),
            "colorfulness": mean([r["colorfulness"] for r in ms]),
        }

    def counts(key):
        table = {}
        for r in results:
            entry = table.setdefault(r[key], {"n": 0, "passed": 0})
            entry["n"] += 1
            entry["passed"] += int(r["pass"])
        return table

    failures = [{"id": r["id"], "style": r["style"],
                 "why": r.get("error") or r.get("reason", "FAIL")}
                for r in results if not r["pass"] or "error" in r]
    return {
        "plan": plan, "total": len(results),
        "passed": sum(r["pass"] for r in results),
        "rendered": sum("contrast" in r for r in results),
        "styles": styles, "failures": failures,
        "flat": [r["id"] for r in results if r.get("flat")],
        "by_outline": counts("outline"), "by_wall": counts("wall"),
        "assets": [{k: r.get(k) for k in ("id", "style", "seed", "pass", "contrast",
                                          "colorfulness", "flat")} for r in results],
    }


def sheet(results, path):
    if not results:
        return
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 14)
    except OSError:
        font = ImageFont.load_default()
    rows = -(-len(results) // COLS)
    img = Image.new("RGB", (COLS * (TILE + PAD) + PAD, rows * (TILE + LAB + PAD) + PAD),
                    (22, 24, 29))
    draw = ImageDraw.Draw(img)
    for k, r in enumerate(results):
        x = PAD + k % COLS * (TILE + PAD)
        y = PAD + k // COLS * (TILE + LAB + PAD)
        try:
            with Image.open(r["frame"]) as tile:
                img.paste(tile.convert("RGB").resize((TILE, TILE), Image.Resampling.LANCZOS), (x, y))
        except Exception:
            draw.rectangle([x, y, x + TILE - 1, y + TILE - 1], fill=(52, 46, 50))
            draw.text((x + TILE // 2, y + TILE // 2), "no render", fill=(200, 120, 120),
                      font=font, anchor="mm")
        draw.rectangle([x, y + TILE, x + TILE - 1, y + TILE + LAB - 1], fill=(34, 37, 44))
        draw.text((x + 8, y + TILE + 8), f'{r["id"]}  {r["style"]}', fill=(235, 235, 235), font=font)
        if r.get("flat"):
            tag, col = "FLAT", (240, 190, 80)
        elif r["pass"] and "error" not in r:
            tag, col = "PASS", (90, 210, 120)
        else:
            tag, col = "FAIL", (235, 90, 90)
        draw.text((x + TILE - 8, y + TILE + 8), tag, fill=col, font=font, anchor="ra")
    img.save(path, quality=92)


def main():
    if len(sys.argv) != 3:
        sys.exit("usage: glaze_run.py outdir plan.json")
    out, plan = Path(sys.argv[1]), load_plan(sys.argv[2])
    data, by_id = ref_records()
    out.mkdir(parents=True, exist_ok=False)
    (out / "frames").mkdir()
    compare.OUT = out
    results = []
    for i, style in enumerate(plan["styles"]):
        n = plan["offset"] + i
        rid = f"{n:04d}"
        src = by_id.get(rid) or by_id.get(str(n)) or (
            data[n] if n < len(data) and isinstance(data[n], dict) else {})
        p = src.get("parameters") if isinstance(src.get("parameters"), dict) else {}
        rec = {"group": "Official", "id": rid, "index": i, "style": style,
               "seed": plan["seed"] + i, "geometry_seed": src.get("seed"), "parameters": p,
               "outline": str(p.get("handle_outline", "?")),
               "wall": str(p.get("wall_path", "?")), "pass": False}
        results.append(rec)
        try:
            with np.load(Path("ref") / f"{rid}.npz", allow_pickle=False) as z:
                sources = [(z["v0"], z["f0"]), (z["v1"], z["f1"])]
            compare.adapt(sources, rec)
            rec["glaze"] = glaze.decorate(Path(rec["scene"]), rec["seed"], style)
            model = mujoco.MjModel.from_xml_path(rec["scene"])
            rec["test"] = mj_test.test(model)
            rec["pass"] = bool(rec["test"].get("pass", False))
            if rec["pass"]:
                png = out / "frames" / f"{rid}.png"
                mj_batch.render(model, png)
                rec["frame"] = str(png)
                rec.update(metrics(png))
            else:
                rec["reason"] = str(rec["test"].get("reason", "FAIL"))
            del model
        except Exception as error:
            rec["pass"] = False
            rec["error"] = f"{type(error).__name__}: {error}"
            rec["traceback"] = traceback.format_exc()
        print(rid, style, "PASS" if rec["pass"] else rec.get("error") or rec.get("reason"),
              "FLAT" if rec.get("flat") else "", file=sys.stderr if "error" in rec else sys.stdout)
    try:
        sheet(results, out / "overview.jpg")
    except Exception as error:
        print("overview ERROR", error, file=sys.stderr)
    feedback = summarize(results, plan)
    dump(out / "feedback.json", feedback)
    dump(out / "manifest.json", {"plan": plan, "mujoco_version": mujoco.__version__,
                                 "total": feedback["total"], "passed": feedback["passed"],
                                 "rendered": feedback["rendered"], "results": results})
    print(f'done {feedback["passed"]}/{feedback["total"]} passed, '
          f'{feedback["rendered"]} rendered, {len(feedback["flat"])} flat -> {out}')
    return 1 if feedback["failures"] else 0


if __name__ == "__main__":
    sys.exit(main())