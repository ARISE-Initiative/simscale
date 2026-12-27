import json
import math
import sys
import traceback
from itertools import zip_longest
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
import trimesh
from PIL import Image, ImageDraw

import mj_batch
import mj_test

OUT = Path("compare")
FIRST_ERROR = True
METRICS = (
    "height_m", "diameter_m", "mass_kg", "aspect", "handle_reach_m",
    "shoulder_diameter_m", "base_diameter_m", "shoulder_base_ratio",
)


def numbers(values):
    return " ".join(f"{float(value):.10g}" for value in values)


def camera(bounds):
    low, high = np.asarray(bounds)
    target = (low + high) / 2
    target[2] += .012
    span = high - low
    distance = (
        .59 * max(span[0], .835 * span[2] + .55 * span[1])
        / math.tan(math.radians(17.5))
        + .5 * (.835 * span[1] + .55 * span[2])
    )
    return target + [0, -.835 * distance, .55 * distance]


def load(source):
    if isinstance(source, Path):
        return trimesh.load(str(source), force="mesh", process=False)
    return trimesh.Trimesh(vertices=source[0], faces=source[1], process=False)


def slice_diameter(body, fraction):
    height = np.ptp(body.vertices[:, 2])
    zvalue = body.bounds[0, 2] + fraction * height
    segments = trimesh.intersections.mesh_plane(
        body, [0, 0, 1], [0, 0, zvalue]
    )
    if not len(segments):
        return None
    return float(np.ptp(segments[:, :, :2].reshape(-1, 2), axis=0).mean())


def write_scene(folder, bounds, properties):
    inertia = properties["inertia"].ravel()[[0, 4, 8, 1, 2, 5]]
    assets = "".join(
        f'<mesh name="{name}_mesh" file="{name}.obj"/>'
        for name in ("body", "handle")
    )
    geoms = "".join(
        f'<geom type="mesh" mesh="{name}_mesh" material="ceramic" '
        'contype="0" conaffinity="0" mass="0" group="1"/>'
        f'<geom name="{name}_contact" type="mesh" mesh="{name}_mesh" '
        'contype="2" conaffinity="1" mass="0" group="3" rgba="0 0 0 0"/>'
        for name in ("body", "handle")
    )
    xml = f'''<mujoco model="mug">
<compiler angle="radian" inertiafromgeom="false"/>
<option gravity="0 0 -9.81" timestep=".001"/>
<default><geom solref=".006 1" friction=".8 .005 .0001"/></default>
<visual>
<global offwidth="768" offheight="768"/>
<quality shadowsize="4096" offsamples="4"/>
<headlight ambient=".25 .25 .25" diffuse=".15 .15 .15" specular="0 0 0"/>
</visual>
<asset>{assets}
<material name="ceramic" rgba=".8 .79 .75 1" specular=".3" shininess=".4"/>
</asset>
<worldbody>
<geom name="floor" type="plane" size="0 0 .1" rgba=".62 .64 .66 1" contype="1" conaffinity="2"/>
<light pos="-1 -2 3" dir="1 2 -3" directional="true" diffuse=".7 .68 .65" castshadow="true"/>
<light pos="2 -1 2" dir="-2 1 -2" directional="true" diffuse=".35 .38 .42" castshadow="false"/>
<light pos="0 2 3" dir="0 -2 -3" directional="true" diffuse=".4 .4 .4" castshadow="false"/>
<camera name="hero" mode="fixed" pos="{numbers(camera(bounds))}" xyaxes="1 0 0 0 .55 .835" fovy="35"/>
<body name="mug" pos="0 0 .012"><freejoint/>
<inertial pos="{numbers(properties["center_mass"])}" mass="{properties["mass"]:.10g}" fullinertia="{numbers(inertia)}"/>
{geoms}</body></worldbody></mujoco>'''
    path = folder / "scene.xml"
    path.write_text(xml, encoding="utf-8")
    return str(path)


def adapt(sources, record):
    meshes = [load(source) for source in sources]
    for mesh in meshes:
        if not isinstance(mesh, trimesh.Trimesh) or not len(mesh.faces):
            raise ValueError("Expected nonempty triangle meshes")
        if not np.isfinite(mesh.vertices).all():
            raise ValueError("Non-finite vertices")
    body, handle = meshes
    origin = np.r_[body.centroid[:2], min(mesh.bounds[0, 2] for mesh in meshes)]
    for mesh in meshes:
        mesh.apply_translation(-origin)
    angle = -math.atan2(handle.centroid[1], handle.centroid[0])
    rotation = trimesh.transformations.rotation_matrix(angle, [0, 0, 1])
    for mesh in meshes:
        mesh.apply_transform(rotation)
    bounds = np.array([
        np.min([mesh.bounds[0] for mesh in meshes], axis=0),
        np.max([mesh.bounds[1] for mesh in meshes], axis=0),
    ])
    height = float(bounds[1, 2] - bounds[0, 2])
    diameter = float(np.ptp(body.vertices[:, :2], axis=0).mean())
    if min(height, diameter) <= 0:
        raise ValueError("Degenerate dimensions")
    shoulder = slice_diameter(body, .8)
    base = slice_diameter(body, .2)
    record.update(
        bounds=bounds.tolist(), height_m=height, diameter_m=diameter,
        aspect=height / diameter,
        handle_reach_m=float(max(0, handle.bounds[1, 0] - body.bounds[1, 0])),
        shoulder_diameter_m=shoulder, base_diameter_m=base,
        shoulder_base_ratio=shoulder / base if shoulder is not None and base else None,
    )
    mass_meshes = [mesh.copy() for mesh in meshes]
    for mesh in mass_meshes:
        if mesh.volume < 0:
            mesh.invert()
    combined = trimesh.util.concatenate(mass_meshes)
    combined.density = 2300
    properties = combined.mass_properties
    values = np.r_[properties["mass"], properties["center_mass"],
                   properties["inertia"].ravel()]
    if (not np.isfinite(values).all() or properties["mass"] <= 0
            or np.linalg.eigvalsh(properties["inertia"]).min() <= 0):
        raise ValueError("Invalid actual-mesh mass properties")
    record["mass_kg"] = float(properties["mass"])
    folder = OUT / "models" / record["group"] / record["id"]
    folder.mkdir(parents=True, exist_ok=True)
    for name, mesh in zip(("body", "handle"), meshes):
        mesh.export(str(folder / f"{name}.obj"),
                    include_texture=False, include_color=False)
    record["scene"] = write_scene(folder, bounds, properties)


def failure(record, key, error):
    global FIRST_ERROR
    record[key] = f"{type(error).__name__}: {error}"
    record[key + "_traceback"] = traceback.format_exc()
    print(record.get("group", ""), record["id"], record[key], file=sys.stderr)
    if FIRST_ERROR:
        traceback.print_exc()
        FIRST_ERROR = False


def main():
    count = int(sys.argv[1]) if len(sys.argv) > 1 else 100
    if not 1 <= count <= 100:
        raise ValueError("count must be between 1 and 100")
    (OUT / "frames").mkdir(parents=True, exist_ok=True)
    groups = {"Pilot": [], "Official": []}
    for label, records in groups.items():
        for index in range(count):
            actual_id = f"mug_{index:04d}" if label == "Pilot" else f"{index:04d}"
            record = {"group": label, "id": actual_id, "pass": False}
            records.append(record)
            try:
                if label == "Official":
                    source = Path("ref") / f"{index:04d}.npz"
                    record["source"] = str(source)
                    with np.load(source, allow_pickle=False) as archive:
                        sources = [(archive["v0"], archive["f0"]),
                                   (archive["v1"], archive["f1"])]
                else:
                    source = Path("review/models") / actual_id
                    record["source"] = str(source)
                    sources = [source / "body.obj", source / "handle.obj"]
                adapt(sources, record)
                model = mujoco.MjModel.from_xml_path(record["scene"])
                record["test"] = mj_test.test(model)
                record["pass"] = bool(record["test"].get("pass", False))
                del model
                if not record["pass"]:
                    print(label, actual_id, record["test"].get("reason", "FAIL"))
            except Exception as error:
                failure(record, "error", error)

    selections = []
    for records in groups.values():
        ordered = sorted(
            [record for record in records if "test" in record],
            key=lambda record: (record["aspect"], record["id"]),
        )
        indices = np.linspace(0, len(ordered) - 1, min(20, len(ordered)))
        selections.append([ordered[index] for index in np.rint(indices).astype(int)])
    sheet = Image.new("RGB", (1040, 2880), (24, 26, 30))
    draw = ImageDraw.Draw(sheet)
    for rank, pair in enumerate(zip_longest(*selections)):
        available = [record for record in pair if record is not None]
        bounds = np.asarray([record["bounds"] for record in available])
        position = numbers(camera([bounds[:, 0].min(axis=0),
                                   bounds[:, 1].max(axis=0)]))
        for column, record in enumerate(pair):
            if record is None:
                continue
            xpos = (2 * (rank % 2) + column) * 260
            ypos = (rank // 2) * 288
            draw.text((xpos + 8, ypos + 265),
                      f'{record["group"]} / {record["id"]}', fill="white")
            try:
                tree = ET.parse(record["scene"])
                tree.find(".//camera").set("pos", position)
                tree.write(record["scene"], encoding="utf-8")
                model = mujoco.MjModel.from_xml_path(record["scene"])
                frame = OUT / "frames" / f'{record["group"]}_{record["id"]}.png'
                mj_batch.render(model, frame)
                del model
                record["frame"] = str(frame)
                record["render_rank"] = rank
                with Image.open(frame) as image:
                    sheet.paste(image.convert("RGB").resize(
                        (260, 260), Image.Resampling.LANCZOS), (xpos, ypos))
            except Exception as error:
                failure(record, "render_error", error)
    try:
        sheet.save(OUT / "pairs.jpg", quality=92)
    except Exception as error:
        failure({"id": "pairs.jpg"}, "error", error)

    summary = {}
    for label, records in groups.items():
        statistics = {}
        for metric in METRICS:
            values = np.asarray([record[metric] for record in records
                                 if record.get(metric) is not None], dtype=float)
            values = values[np.isfinite(values)]
            statistics[metric] = (
                dict(mean=float(values.mean()), std=float(values.std()),
                     min=float(values.min()), max=float(values.max()),
                     count=len(values)) if len(values) else None
            )
        passed = sum(record["pass"] for record in records)
        summary[label] = dict(total=len(records), passed=passed,
                              failed=len(records) - passed, statistics=statistics)
        print(label, json.dumps(summary[label]))
    output = dict(
        mujoco_version=mujoco.__version__, density_kg_m3=2300,
        collision="Per-part convex mesh, floor contact only; no hang test",
        mass_method="Actual mesh integrals, reversed part winding corrected, overlaps summed",
        diameter_method="Mean X/Y extent; body slices at 20% and 80% of body height",
        summary=summary, results=groups,
    )
    (OUT / "results.json").write_text(
        json.dumps(output, indent=2, allow_nan=False,
                   default=lambda value: value.tolist() if hasattr(value, "tolist")
                   else str(value)), encoding="utf-8"
    )


if __name__ == "__main__":
    main()