import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw


def hang(scene, body, handle, peg_center, contact_params=None):
    """Planar proxy release; peg_center uses mesh-local XZ coordinates."""
    metrics = {"hang_ok": False, "finite": False}
    try:
        root = ET.parse(scene).getroot()
        base = Path(scene).resolve().parent
        compiler = root.find("compiler")
        if compiler is None:
            compiler = ET.SubElement(root, "compiler")
        for key in ("meshdir", "texturedir"):
            compiler.set(key, str(base / compiler.get(key, "")))
        compiler.set("inertiafromgeom", "auto")
        for include in root.iter("include"):
            include.set("file", str(base / include.get("file")))
        for parent in root.iter():
            for child in list(parent):
                if child.tag == "geom" and child.get("name") in (
                    "floor", "body_contact", "handle_contact"
                ):
                    parent.remove(child)
        mug = root.find(".//body[@name='mug']")
        if mug is None or mug.find("inertial") is None:
            raise ValueError("mug requires explicit inertia")
        for key in ("quat", "euler", "axisangle", "xyaxes", "zaxis"):
            mug.attrib.pop(key, None)
        mug.set("pos", "0 0 .012")
        for geom in mug.iter("geom"):
            geom.set("contype", "0")
            geom.set("conaffinity", "0")
        if mug.find("freejoint") is None and mug.find("joint[@type='free']") is None:
            ET.SubElement(mug, "freejoint")
        option = root.find("option")
        if option is None:
            option = ET.SubElement(root, "option")
        option.set("timestep", ".001")
        option.set("gravity", "0 0 -9.81")

        vertices = np.vstack((body.vertices, handle.vertices))
        center = np.asarray(peg_center, dtype=float)
        if center.shape != (2,) or not np.isfinite(vertices).all() or not np.isfinite(center).all():
            raise ValueError("invalid coordinates")
        pitch = .001
        origin = vertices[:, [0, 2]].min(axis=0) - pitch
        shape = np.ceil(
            (vertices[:, [0, 2]].max(axis=0) - origin) / pitch
        ).astype(int) + 2
        image = Image.new("L", tuple(map(int, shape)))
        draw = ImageDraw.Draw(image)
        for mesh in (body, handle):
            projected = (np.asarray(mesh.vertices)[:, [0, 2]] - origin) / pitch
            for face in mesh.faces:
                draw.polygon([tuple(point) for point in projected[face]], fill=1)
        mask = np.asarray(image)
        outside = image.copy()
        ImageDraw.floodfill(outside, (0, 0), 2)
        pixel = (center - origin) / pitch
        rows, columns = np.indices(mask.shape)
        disk = (columns - pixel[0]) ** 2 + (rows - pixel[1]) ** 2 <= 7 ** 2
        verified = bool(
            np.all(pixel >= 7)
            and np.all(pixel + 7 < shape)
            and np.all(np.asarray(outside)[disk] == 0)
        )
        metrics["hole_verified"] = verified
        if not verified:
            return metrics

        def numbers(values):
            return " ".join(map(str, values))

        contact_attrs = {"friction": ".8 .005 .0001"}
        if contact_params is not None:
            contact_attrs = dict(contact_params)

        def box(parent, name, position, size):
            ET.SubElement(
                parent, "geom", name=name, type="box",
                pos=numbers(position), size=numbers(size),
                density="0", contype="1", conaffinity="1",
                **contact_attrs,
            )

        middle = float(vertices[:, 1].mean())
        opened = {}
        count = 0
        for row in range(len(mask) + 1):
            edges = (
                np.flatnonzero(np.diff(np.r_[0, mask[row], 0].astype(int)))
                if row < len(mask) else np.array([], dtype=int)
            )
            runs = set(map(tuple, edges.reshape(-1, 2)))
            for start, end in set(opened) - runs:
                first = opened.pop((start, end))
                box(
                    mug, "hang_proxy_" + str(count),
                    (origin[0] + (start + end) * pitch / 2,
                     middle, origin[1] + (first + row) * pitch / 2),
                    ((end - start) * pitch / 2, .004,
                     (row - first) * pitch / 2),
                )
                count += 1
            for run in runs:
                opened.setdefault(run, row)

        world = root.find("worldbody")
        span = float(max(abs(vertices[:, 1] - middle)) + .02)
        height = float(center[1] + .012)
        ET.SubElement(
            world, "geom", name="hang_peg", type="cylinder",
            pos=numbers((center[0], middle, height)),
            quat=".7071067811865476 .7071067811865476 0 0",
            size=numbers((.006, span)), contype="1", conaffinity="1",
            **contact_attrs,
        )
        for index, end in enumerate((-span, span)):
            box(world, "hang_support_" + str(index),
                (center[0], middle + end, height - .02),
                (.01, .006, .02))

        model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
        data = mujoco.MjData(model)
        peg = model.geom("hang_peg").id
        mug_id = model.body("mug").id
        hits = 0
        force = np.zeros(6)
        for step in range(2000):
            mujoco.mj_step(model, data)
            if not np.isfinite(data.qpos).all() or not np.isfinite(data.qvel).all():
                return metrics
            if step >= 1750:
                contact = False
                for item in range(data.ncon):
                    pair = data.contact[item]
                    other = pair.geom2 if pair.geom1 == peg else pair.geom1
                    if peg in (pair.geom1, pair.geom2) and model.geom_bodyid[other] == mug_id:
                        mujoco.mj_contactForce(model, data, item, force)
                        contact |= bool(pair.dist <= .0001 and force[0] > .01)
                hits += int(contact)
        mujoco.mj_forward(model, data)
        joint = model.body_jntadr[mug_id]
        address = model.jnt_dofadr[joint]
        velocity = data.qvel[address:address + 6]
        linear = float(np.linalg.norm(velocity[:3]))
        angular = float(np.linalg.norm(velocity[3:]))
        below = float(height - data.subtree_com[mug_id, 2])
        finite = bool(np.isfinite([linear, angular, below]).all())
        warnings = sum(warning.number for warning in data.warning)
        metrics.update(
            finite=finite, contact_fraction=hits / 250,
            com_below_support_m=below, final_speed_m_s=linear,
            final_angular_speed_rad_s=angular, warnings=int(warnings),
            proxy_boxes=count,
            hang_ok=bool(finite and not warnings and hits >= 225
                         and contact and below > .002
                         and linear < .05 and angular < .5),
        )
    except Exception as error:
        metrics["error"] = str(error)
    return metrics
