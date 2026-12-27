"""Mug adapter for MuJoCo. Run generated Python in a disposable worker."""
import hashlib
import importlib.util
import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np
import trimesh
from PIL import Image, ImageDraw

import scene_io
import mj_test
import quality
import usd_export


def dump(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False, default=json_value), encoding="utf8")


def json_value(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"Unsupported JSON value {type(value).__name__}")


def load_generator(path):
    spec = importlib.util.spec_from_file_location("generated_asset", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def materialize(module, seed, folder):
    scene = folder / "scene.xml"
    tree = ET.parse(scene)
    root = tree.getroot()
    asset = root.find("asset")
    asset.remove(asset.find("material[@name='ceramic']"))
    finishes = [dict(module.finish(seed, part)) for part in ("body", "handle")]
    for finish in finishes:
        finish["material"] = finish.get("material", finish.get("material_family", "unknown"))
        friction = np.asarray(finish["friction"], dtype=float).reshape(-1)
        if len(friction) == 1:
            friction = np.r_[friction, .005, .0001]
        if len(friction) != 3 or not np.isfinite(friction).all() or min(friction) < 0:
            raise ValueError("Invalid friction")
        finish["friction"] = friction.tolist()
    densities = [float(f["density_kg_m3"]) for f in finishes]
    friction = [f["friction"] for f in finishes]
    if not np.isfinite(densities).all() or min(densities) <= 0:
        raise ValueError("Invalid physical material")
    if not np.isclose(*densities) or not np.allclose(*friction):
        raise ValueError("This rigid-body adapter expects one density and friction")
    root.find("default/geom").set("friction", " ".join(map(str, friction[0])))
    for key, size in (("solref", 2), ("solimp", 5)):
        values = [np.asarray(f[key], dtype=float) for f in finishes]
        if any(v.shape != (size,) or not np.isfinite(v).all() for v in values):
            raise ValueError(f"Invalid {key}")
        if not np.allclose(*values):
            raise ValueError("This adapter expects shared contact parameters")
        if key == "solref" and (values[0][0] < .002 or values[0][1] <= 0):
            raise ValueError("solref needs time constant >= 2 timesteps and positive damping")
        if key == "solimp":
            dmin, dmax, width, midpoint, power = values[0]
            if not (0 < dmin <= dmax < 1 and width > 0 and 0 < midpoint < 1 and power >= 1):
                raise ValueError("Invalid impedance")
        root.find("default/geom").set(key, " ".join(map(str, values[0])))
    for part, finish in zip(("body", "handle"), finishes):
        spec = float(finish["specular"])
        shine = float(finish["shininess"])
        rgba = np.asarray(finish["rgba"], dtype=float)
        if not (0 <= spec <= 1 and 0 <= shine <= 1 and rgba.shape == (4,)
                and np.isfinite(rgba).all() and ((rgba >= 0) & (rgba <= 1)).all()):
            raise ValueError("Invalid visual finish")
        ET.SubElement(asset, "material", name=f"{part}_finish",
                      specular=str(spec), shininess=str(shine), rgba=" ".join(map(str, rgba)))
        for geom in root.iter("geom"):
            if geom.get("mesh") == f"{part}_mesh" and geom.get("contype") == "0":
                geom.set("material", f"{part}_finish")
    tree.write(scene, encoding="utf8", xml_declaration=True)
    return finishes


def run(folder, count):
    folder = Path(folder).resolve()
    source = folder / "generator.py"
    if (folder / "feedback.json").exists():
        raise ValueError("Existing evaluation; use a fresh round")
    module = load_generator(source)
    rows = []
    frames = folder / "frames"
    frames.mkdir(exist_ok=False)
    sheet = Image.new("RGB", (960, 265 * ((min(count, 12) + 3) // 4)), "#19212a")
    draw = ImageDraw.Draw(sheet)
    for i in range(count):
        seed = 311 + i
        row = dict(id=f"{i:04d}", seed=seed, group="assets", passed=False)
        rows.append(row)
        try:
            body, handle, meta = module.build(seed)
            row["metadata"] = meta
            body, handle = quality.align_parts(body, handle)
            row["category"] = quality.vessel(body, handle)
            scene_io.adapt((body, handle), row, folder)
            scene = Path(row["scene"])
            row["finish"] = materialize(module, seed, scene.parent)
            density = float(row["finish"][0]["density_kg_m3"])
            volume = quality.author_mass(scene, body, handle, density)
            row["union_volume_m3"] = volume
            row["overlap_volume_m3"] = float(body.volume + handle.volume - volume)
            row["collision_hulls"] = quality.collision_parts(scene, body, handle)
            model = mujoco.MjModel.from_xml_path(str(scene))
            row["rigid_body"] = quality.rigid_body(model, density, volume)
            row["mass_kg"] = row["rigid_body"].get("mass_kg")
            row["collision_cavity"] = quality.collision_cavity(model, body)
            row["table"] = mj_test.test(model)
            usd_path, _ = usd_export.export(scene, model, (body, handle), row["finish"])
            row["usd"] = usd_export.validate(usd_path)
            row["usd"]["path"] = str(usd_path)
            path = frames / f"{i:04d}.png"
            scene_io.render(model, path)
            with Image.open(path) as im:
                crop = np.asarray(im.convert("RGB"), dtype=float)
                row["image_std"] = float(crop.std())
                if i < 12:
                    x, y = i % 4 * 240, i // 4 * 265
                    sheet.paste(im.resize((236, 236)), (x, y))
                    draw.text((x + 5, y + 239), f"{seed}", fill="white")
            row["passed"] = bool(row["category"]["pass_"] and row["rigid_body"]["pass_"]
                                 and row["collision_cavity"]["pass_"] and row["table"]["pass"]
                                 and row["usd"]["pass_"])
        except Exception as error:
            row["error"] = f"{type(error).__name__}: {error}"
        try:
            json.dumps(row, allow_nan=False, default=json_value)
        except (TypeError, ValueError) as error:
            row.clear()
            row.update(id=f"{i:04d}", seed=seed, group="assets", passed=False,
                       error=f"Invalid generator output: {error}")
    sheet.save(folder / "overview.jpg", quality=92)
    dump(folder / "results.json", rows)
    good = [r for r in rows if "image_std" in r]
    families = {}
    for row in rows:
        if row.get("finish"):
            name = str(row["finish"][0].get("material", "unknown"))
            families[name] = families.get(name, 0) + 1
    feedback = dict(total=count, passed=sum(r["passed"] for r in rows),
                    rendered=len(good),
                    checks={key: sum(bool(r.get(key, {}).get("pass_" if key != "table" else "pass"))
                                     for r in rows)
                            for key in ("category", "rigid_body", "collision_cavity", "table", "usd")},
                    source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                    failures=[dict(seed=r["seed"], error=r.get("error"),
                                     category=r.get("category"), rigid_body=r.get("rigid_body"),
                                     collision_cavity=r.get("collision_cavity"), table=r.get("table"),
                                     usd=r.get("usd"))
                              for r in rows if not r["passed"]][:8],
                    material_counts=families,
                    appearance=[dict(seed=r["seed"], finish=r.get("finish"),
                                     image_std=r["image_std"]) for r in good[:12]],
                    note="Task-independent rigid-body and handled-vessel checks. Hulls and contact values are approximations. Image std is diagnostic only.")
    dump(folder / "feedback.json", feedback)
    return feedback


if __name__ == "__main__":
    run(sys.argv[1], int(sys.argv[2]))
