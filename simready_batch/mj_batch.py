import argparse, json, sys, traceback
from pathlib import Path

import numpy as np
import mujoco
from PIL import Image, ImageDraw, ImageFont

import mj_export
import mj_test


def to_json(o):
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    if isinstance(o, (set, tuple)):
        return list(o)
    return str(o)


def ratio(rec):
    p = rec.get("parameters", {})
    try:
        return float(p.get("height", 0)) / max(float(p.get("radius", 1)), 1e-9)
    except (TypeError, ValueError):
        return 0.0


def select_even(items, n):
    items = sorted(items, key=lambda r: (ratio(r), r["id"]))
    if n <= 0 or not items:
        return []
    if n >= len(items):
        return items
    idx = np.linspace(0, len(items) - 1, n).round().astype(int)
    return [items[i] for i in dict.fromkeys(idx.tolist())]


def render(model, path):
    model.vis.global_.offwidth = max(model.vis.global_.offwidth, 768)
    model.vis.global_.offheight = max(model.vis.global_.offheight, 768)
    data = mujoco.MjData(model)
    mujoco.mj_resetData(model, data)
    for _ in range(int(round(1.0 / model.opt.timestep))):
        mujoco.mj_step(model, data)
    with mujoco.Renderer(model, 768, 768) as r:
        r.update_scene(data, camera="hero")
        Image.fromarray(r.render()).save(path)


def font(size):
    try:
        return ImageFont.truetype("DejaVuSans.ttf", size)
    except OSError:
        return ImageFont.load_default()


def contact_sheet(entries, out, cols=4, tile=300, pad=16, label=36):
    if not entries:
        return
    rows = (len(entries) + cols - 1) // cols
    W = cols * tile + (cols + 1) * pad
    H = rows * (tile + label) + (rows + 1) * pad
    sheet = Image.new("RGB", (W, H), (24, 26, 30))
    draw, f = ImageDraw.Draw(sheet), font(15)
    for i, (rid, ok, png) in enumerate(entries):
        x = pad + (i % cols) * (tile + pad)
        y = pad + (i // cols) * (tile + label + pad)
        try:
            img = Image.open(png).convert("RGB").resize((tile, tile), Image.LANCZOS)
        except Exception:
            img = Image.new("RGB", (tile, tile), (60, 60, 60))
        sheet.paste(img, (x, y))
        status = "PASS" if ok else "FAIL"
        draw.text((x + 6, y + tile + 9), f"{i + 1:02d}  {rid}", fill=(230, 230, 230), font=f)
        sw = draw.textlength(status, font=f)
        draw.text((x + tile - sw - 6, y + tile + 9), status,
                  fill=(90, 210, 120) if ok else (235, 90, 90), font=f)
    sheet.save(out, quality=92)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("manifest")
    ap.add_argument("outdir")
    ap.add_argument("--limit", type=int, default=100)
    ap.add_argument("--frames", type=int, default=20)
    a = ap.parse_args(argv)

    out = Path(a.outdir)
    (out / "models").mkdir(parents=True, exist_ok=True)
    (out / "frames").mkdir(parents=True, exist_ok=True)

    man = json.loads(Path(a.manifest).read_text(encoding="utf-8"))
    records = (man.get("assets", []) if isinstance(man, dict) else man)[: a.limit]

    results, models = [], {}
    for n, rec in enumerate(records, 1):
        rid = str(rec.get("id", f"asset_{n:04d}"))
        res = {"id": rid, "parameters": rec.get("parameters", {}), "pass": False}
        try:
            xml = mj_export.export(rec, out / "models" / rid)
            res["scene"] = str(xml)
            model = mujoco.MjModel.from_xml_path(str(xml))
            t = mj_test.test(model)
            res["pass"] = bool(t.get("pass", False))
            res["reason"] = t.get("reason", "")
            res["test"] = t
            models[rid] = model
        except Exception as e:
            res["error"] = f"{type(e).__name__}: {e}"
            res["traceback"] = traceback.format_exc()
        results.append(res)
        msg = "PASS" if res["pass"] else "FAIL " + (res.get("error") or str(res.get("reason", "")))
        print(f"[{n}/{len(records)}] {rid}: {msg}")

    by_id = {r["id"]: r for r in results}
    chosen = select_even([r for r in records if str(r.get("id")) in models], a.frames)
    entries = []
    for rec in chosen:
        rid = str(rec["id"])
        png = out / "frames" / f"{rid}.png"
        try:
            render(models[rid], png)
            by_id[rid]["frame"] = str(png)
            entries.append((rid, by_id[rid]["pass"], png))
            print(f"render {rid}: ok")
        except Exception as e:
            by_id[rid]["render_error"] = f"{type(e).__name__}: {e}"
            print(f"render {rid}: ERROR {e}", file=sys.stderr)

    try:
        contact_sheet(entries, out / "overview.jpg")
    except Exception as e:
        print(f"contact sheet ERROR {e}", file=sys.stderr)

    passed = sum(r["pass"] for r in results)
    summary = {
        "mujoco_version": mujoco.__version__,
        "total": len(results),
        "passed": passed,
        "failed": len(results) - passed,
        "rendered": [e[0] for e in entries],
        "results": results,
    }
    (out / "results.json").write_text(json.dumps(summary, indent=2, default=to_json), encoding="utf-8")
    print(f"done: {passed}/{len(results)} passed, {len(entries)} rendered -> {out}")
    return 0 if passed == len(results) else 1


if __name__ == "__main__":
    sys.exit(main())