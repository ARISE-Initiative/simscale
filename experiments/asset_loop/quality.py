"""Task-independent checks for the current upright, handled-vessel adapter."""
from pathlib import Path
import math
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
import trimesh


def align_parts(body, handle):
    """Use the same frame as compare.adapt for exported and tested geometry."""
    parts = (body.copy(), handle.copy())
    origin = np.r_[body.centroid[:2], min(m.bounds[0, 2] for m in parts)]
    angle = -math.atan2(handle.centroid[1] - origin[1], handle.centroid[0] - origin[0])
    transform = trimesh.transformations.rotation_matrix(angle, [0, 0, 1])
    for part in parts:
        part.apply_translation(-origin)
        part.apply_transform(transform)
    return parts


def vertical_hits(triangles, xy):
    """Distinct intersections of a vertical line with a triangle mesh."""
    a, b, c = triangles[:, 0], triangles[:, 1], triangles[:, 2]
    u, v = b[:, :2] - a[:, :2], c[:, :2] - a[:, :2]
    d = np.asarray(xy) - a[:, :2]
    det = u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]
    valid = np.abs(det) > 1e-16
    det = np.where(valid, det, 1.)
    s = (d[:, 0] * v[:, 1] - d[:, 1] * v[:, 0]) / det
    t = (u[:, 0] * d[:, 1] - u[:, 1] * d[:, 0]) / det
    valid &= (s >= -1e-10) & (t >= -1e-10) & (s + t <= 1 + 1e-10)
    z = a[:, 2] + s * (b[:, 2] - a[:, 2]) + t * (c[:, 2] - a[:, 2])
    return np.unique(np.round(z[valid], 9))


def vessel(body, handle):
    meshes = (body, handle)
    valid = all(len(m.faces) and np.isfinite(m.vertices).all() and m.is_volume
                for m in meshes)
    if not valid:
        return dict(pass_=False, reason="Invalid closed part")
    low, high = body.bounds
    height = float(high[2] - low[2])
    center = (low[:2] + high[:2]) / 2
    radius = float(np.min(high[:2] - low[:2]) / 2)
    if height <= 0 or radius <= 0:
        return dict(pass_=False, reason="Degenerate vessel")
    depths = []
    for dx in (-.12, .013, .14):
        for dy in (-.13, .017, .12):
            hits = vertical_hits(body.triangles, center + radius * np.array([dx, dy]))
            depths.append(float(high[2] - hits[-1]) if len(hits) >= 2 else 0.)
    # This is a geometry sanity check for an open cavity, with a configurable
    # adapter heuristic of 20% of height. It imposes no hook or gripper size.
    cavity = min(depths) >= .2 * height
    # Look for actual overlap of sampled handle vertices with the body solid.
    # A small sample makes this an attachment check, not a proof of union.
    vertices = np.asarray(handle.vertices)
    near = vertices[(vertices[:, 0] <= high[0] + .002) &
                    (vertices[:, 1] >= low[1]) & (vertices[:, 1] <= high[1])]
    if len(near) > 96:
        near = near[np.linspace(0, len(near) - 1, 96).astype(int)]
    attached = False
    for p in near:
        hits = vertical_hits(body.triangles, p[:2] + [1e-8, 2e-8])
        if np.count_nonzero(hits > p[2] + 1e-7) % 2:
            attached = True
            break
    return dict(pass_=bool(cavity and attached), cavity_open=bool(cavity),
                min_cavity_depth_m=min(depths), handle_attached=attached,
                reason="ok" if cavity and attached else "Inspect cavity or handle attachment")


def rigid_body(model, density, volume):
    body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "mug")
    if body < 0:
        return dict(pass_=False, reason="Missing rigid body")
    mass = float(model.body_mass[body])
    inertia = np.asarray(model.body_inertia[body], dtype=float)
    finite = bool(np.isfinite([mass, *inertia]).all())
    positive = finite and mass > 0 and bool(np.all(inertia > 0))
    triangle = positive and bool(2 * inertia.max() <= inertia.sum() + 1e-10)
    consistent = finite and math.isclose(mass, density * volume, rel_tol=1e-5, abs_tol=1e-9)
    return dict(pass_=bool(positive and triangle and consistent), mass_kg=mass,
                principal_inertia_kg_m2=inertia.tolist(), positive=bool(positive),
                inertia_triangle=bool(triangle), density_volume_consistent=bool(consistent))


def author_mass(scene, body, handle, density):
    """Integrate the union so the overlapping handle roots count only once."""
    solid = trimesh.boolean.union([body, handle], engine="manifold", check_volume=True)
    if not isinstance(solid, trimesh.Trimesh) or not solid.is_volume or solid.body_count != 1:
        raise ValueError("Body/handle union is not a valid solid")
    solid.density = density
    props = solid.mass_properties
    if not np.isfinite(np.r_[props["mass"], props["center_mass"],
                              props["inertia"].ravel()]).all() or props["mass"] <= 0:
        raise ValueError("Invalid union mass properties")
    tree = ET.parse(scene)
    inertial = tree.find(".//body[@name='mug']/inertial")
    inertial.set("mass", str(float(props["mass"])))
    inertial.set("pos", " ".join(map(str, props["center_mass"])))
    inertia = props["inertia"].ravel()[[0, 4, 8, 1, 2, 5]]
    inertial.set("fullinertia", " ".join(map(str, inertia)))
    tree.write(scene, encoding="utf8", xml_declaration=True)
    return float(solid.volume)


def collision_parts(scene, body, handle):
    """Replace whole-part convex collisions with local convex hulls.

    This adapter assumes an upright vessel with its handle on +X. The hulls
    approximate the surface and should be checked in the target simulator.
    """
    scene = Path(scene)
    tree = ET.parse(scene)
    root = tree.getroot()
    assets = root.find("asset")
    mug = root.find(".//body[@name='mug']")
    for geom in list(mug):
        if geom.tag == "geom" and geom.get("name") in ("body_contact", "handle_contact"):
            mug.remove(geom)
    centers = body.triangles_center
    angle = np.mod(np.arctan2(centers[:, 1], centers[:, 0]), 2 * np.pi)
    low, high = body.bounds[:, 2]
    sectors = np.minimum((angle / (2 * np.pi) * 24).astype(int), 23)
    levels = np.clip(((centers[:, 2] - low) / (high - low) * 3).astype(int), 0, 2)
    # Keep the bottom and lip surfaces separate from the walls. Combining
    # floor triangles with wall triangles creates wedges inside the cavity.
    horizontal = (np.abs(body.face_normals[:, 2]) >= .7).astype(int)
    xy_low, xy_high = body.bounds[:, :2]
    xy_center = (xy_low + xy_high) / 2
    radial = np.linalg.norm((centers[:, :2] - xy_center) / ((xy_high - xy_low) / 2), axis=1)
    radial_band = np.where(horizontal, 6, np.clip((radial * 6).astype(int), 0, 5))
    hc = handle.triangles_center[:, [0, 2]]
    hlow, hhigh = handle.bounds[:, [0, 2]]
    cells = np.clip(((hc - hlow) / np.maximum(hhigh - hlow, 1e-9) * [5, 6]).astype(int),
                    [0, 0], [4, 5])
    count = 0
    for label, mesh, groups in (("body", body, (sectors * 3 + levels) * 7 + radial_band),
                                ("handle", handle, cells[:, 0] * 6 + cells[:, 1])):
        for group in np.unique(groups):
            vertices = np.unique(mesh.triangles[groups == group].reshape(-1, 3), axis=0)
            if len(vertices) < 4 or np.linalg.matrix_rank(vertices - vertices.mean(axis=0)) < 3:
                continue
            hull = trimesh.convex.convex_hull(vertices)
            name = f"collision_{label}_{int(group)}"
            hull.export(str(scene.parent / (name + ".obj")), include_texture=False)
            ET.SubElement(assets, "mesh", name=name, file=name + ".obj")
            ET.SubElement(mug, "geom", name=name, type="mesh", mesh=name, mass="0",
                          contype="2", conaffinity="1", group="3", rgba="0 0 0 0")
            count += 1
    if not count:
        raise ValueError("No collision hulls generated")
    tree.write(scene, encoding="utf8", xml_declaration=True)
    return count


def collision_cavity(model, body):
    """Check the compiled MuJoCo collision meshes along central vertical rays."""
    low, high = body.bounds
    center = (low[:2] + high[:2]) / 2
    radius = float(np.min(high[:2] - low[:2]) / 2)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    mug = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "mug")
    offset = np.asarray(data.xpos[mug])
    rotation = np.asarray(data.xmat[mug]).reshape(3, 3)
    groups = np.zeros(6, dtype=np.uint8)
    groups[3] = 1
    # MuJoCo ray queries skip fully transparent geoms. Make only the collision
    # group visible for this query and restore it before rendering.
    collision_ids = np.flatnonzero(model.geom_group == 3)
    alpha = model.geom_rgba[collision_ids, 3].copy()
    model.geom_rgba[collision_ids, 3] = 1
    distances, errors = [], []
    triangles = body.triangles
    try:
        samples = [(0.013, .017)] + [(r * np.cos(a), r * np.sin(a))
                  for r in (.35, .65) for a in np.linspace(.13, 2 * np.pi + .13, 8, endpoint=False)]
        for dx, dy in samples:
            xy = center + radius * np.array([dx, dy])
            local = np.array([*xy, high[2] + .05])
            point = offset + rotation @ local
            geom = np.array([-1], dtype=np.int32)
            distance = mujoco.mj_ray(model, data, point, rotation @ np.array([0., 0., -1.]),
                                     groups, 1, -1, geom)
            distances.append(None if distance < 0 else float(distance - .05))
            hits = vertical_hits(triangles, xy)
            errors.append(None if distance < 0 or not len(hits) else
                          abs(float(distance - (high[2] + .05 - hits[-1]))))
    finally:
        model.geom_rgba[collision_ids, 3] = alpha
    tolerance = max(.002, .02 * float(high[2] - low[2]))
    ok = all(d is not None and .2 * (high[2] - low[2]) <= d <= high[2] - low[2] + .001
             for d in distances) and all(e is not None and e <= tolerance for e in errors)
    return dict(pass_=bool(ok), sampled_depth_m=distances, surface_error_m=errors,
                tolerance_m=tolerance)
