import math
from pathlib import Path

from PIL import Image
import mug


def export(record, folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    p = record["parameters"]
    radius, height, wall = (float(p[key]) for key in ("radius", "height", "wall"))
    mass = float(record["mass_kg"])
    if mass <= 0 or not 0 < wall < min(radius, height):
        raise ValueError("Mass and mug dimensions must be positive and consistent.")

    body = mug.body_mesh(p)
    handle = mug.handle_mesh(p)
    vertices = [tuple(map(float, point)) for point in body[0]]
    handle_vertices = [tuple(map(float, point)) for point in handle[0]]
    zmin = min(point[2] for point in vertices)
    zmax = max(point[2] for point in vertices)

    def numbers(values):
        return " ".join(format(float(value), ".10g") for value in values)

    def rgb8(color):
        return tuple(round(255 * max(0, min(1, float(value)))) for value in color)

    base = rgb8(p["base_color"])
    pixels = []
    for row in range(512):
        zvalue = zmax - (zmax - zmin) * row / 511
        stripe = rgb8(mug.stripe_color(p, p["radius"], zvalue))
        pixels.extend([stripe] * 32 + [base] * 32)
    image = Image.new("RGB", (64, 512))
    image.putdata(pixels)
    image.save(folder / "stripes.png")

    def write_obj(filename, mesh, outer_wall):
        points, counts, indices, colors = mesh
        points = [tuple(map(float, point)) for point in points]
        lines = ["v " + numbers(point) for point in points]
        offset = 0
        uv_count = 0
        tolerance = max(radius * 1e-5, 1e-9)
        for count in counts:
            count = int(count)
            polygon = [int(index) for index in indices[offset:offset + count]]
            offset += count
            selected = [points[index] for index in polygon]
            striped = (
                outer_wall
                and all(abs(math.hypot(point[0], point[1]) - radius) < tolerance
                        for point in selected)
                and max(point[2] for point in selected)
                - min(point[2] for point in selected) > tolerance
            )
            references = []
            for index in polygon:
                uv_count += 1
                uv = (.25, (points[index][2] - zmin) / (zmax - zmin))
                lines.append("vt " + numbers(uv if striped else (.75, .5)))
                references.append(f"{index + 1}/{uv_count}")
            for corner in range(1, count - 1):
                lines.append("f " + " ".join(
                    (references[0], references[corner], references[corner + 1])))
        (folder / filename).write_text("\n".join(lines) + "\n", encoding="utf-8")

    write_obj("body.obj", body, True)
    write_obj("handle.obj", handle, False)

    inner = radius - wall
    bounds = [
        (min(point[axis] for point in handle_vertices),
         max(point[axis] for point in handle_vertices))
        for axis in range(3)
    ]
    hx = sum(bounds[0]) / 2
    hz = sum(bounds[2]) / 2
    semi_x = max((bounds[0][1] - bounds[0][0]) / 2 - p["handle_tube"], 1e-8)
    semi_z = max((bounds[2][1] - bounds[2][0]) / 2 - p["handle_tube"], 1e-8)
    tube = float(p["handle_tube"])
    perimeter = math.pi * (
        3 * (semi_x + semi_z)
        - math.sqrt((3 * semi_x + semi_z) * (semi_x + 3 * semi_z)))
    radial = radius ** 2 + inner ** 2
    side_i = (3 * radial + height ** 2) / 12
    base_i = (3 * inner ** 2 + wall ** 2) / 12
    parts = [
        (math.pi * (radius ** 2 - inner ** 2) * height,
         0, zmin + height / 2, (side_i, side_i, radial / 2)),
        (math.pi * inner ** 2 * wall,
         0, zmin + wall / 2, (base_i, base_i, inner ** 2 / 2)),
        (perimeter * math.pi * tube ** 2, hx, hz,
         (semi_z ** 2 / 2 + tube ** 2 / 4,
          (semi_x ** 2 + semi_z ** 2) / 2 + tube ** 2 / 2,
          semi_x ** 2 / 2 + tube ** 2 / 4)),
    ]
    volume = sum(part[0] for part in parts)
    parts = [(mass * volume_part / volume, x, z, inertia)
             for volume_part, x, z, inertia in parts]
    cx = sum(weight * x for weight, x, z, inertia in parts) / mass
    cz = sum(weight * z for weight, x, z, inertia in parts) / mass
    ixx = sum(weight * (inertia[0] + (z - cz) ** 2)
              for weight, x, z, inertia in parts)
    iyy = sum(weight * (inertia[1] + (x - cx) ** 2 + (z - cz) ** 2)
              for weight, x, z, inertia in parts)
    izz = sum(weight * (inertia[2] + (x - cx) ** 2)
              for weight, x, z, inertia in parts)
    ixz = -sum(weight * (x - cx) * (z - cz)
               for weight, x, z, inertia in parts)

    boxes = []
    for index, (tag, center, halfsize, axis, angle) in enumerate(mug.collision_boxes(p)):
        if axis not in ("Z", "Y"):
            raise ValueError("Collision rotation axis must be Z or Y.")
        sine, cosine = math.sin(angle / 2), math.cos(angle / 2)
        quat = (cosine, 0, sine if axis == "Y" else 0, sine if axis == "Z" else 0)
        boxes.append(
            f'<geom name="box_{index}" type="box" pos="{numbers(center)}" '
            f'size="{numbers(halfsize)}" quat="{numbers(quat)}" '
            'mass="0" group="3" rgba="0 0 0 0"/>')

    all_points = vertices + handle_vertices
    low = [min(point[axis] for point in all_points) for axis in range(3)]
    high = [max(point[axis] for point in all_points) for axis in range(3)]
    target = [(low[axis] + high[axis]) / 2 for axis in range(3)]
    target[2] += .012
    span = [high[axis] - low[axis] for axis in range(3)]
    distance = (
        .59 * max(span[0], .835 * span[2] + .55 * span[1])
        / math.tan(math.radians(17.5))
        + .5 * (.835 * span[1] + .55 * span[2]))
    camera = (target[0], target[1] - .835 * distance, target[2] + .55 * distance)
    smooth = 1 - max(0, min(1, float(p["roughness"])))
    material = f'specular="{.6 * smooth:.5g}" shininess="{.8 * smooth:.5g}"'
    xml = f'''<mujoco model="mug">
<compiler angle="radian" inertiafromgeom="false"/>
<option gravity="0 0 -9.81" timestep=".001"/>
<default><geom solref=".006 1" friction=".8 .005 .0001"/></default>
<visual>
<global offwidth="768" offheight="768"/>
<quality shadowsize="4096" offsamples="4"/>
<headlight ambient=".25 .25 .25" diffuse=".15 .15 .15" specular="0 0 0"/>
</visual>
<asset>
<mesh name="body_mesh" file="body.obj"/>
<mesh name="handle_mesh" file="handle.obj"/>
<texture name="stripes" type="2d" file="stripes.png"/>
<material name="body_material" texture="stripes" texuniform="false" {material}/>
<material name="handle_material" rgba="{numbers(p["base_color"])} 1" {material}/>
</asset>
<worldbody>
<geom name="floor" type="plane" size="0 0 .1" rgba=".62 .64 .66 1"/>
<light pos="-1 -2 3" dir="1 2 -3" directional="true" diffuse=".7 .68 .65" castshadow="true"/>
<light pos="2 -1 2" dir="-2 1 -2" directional="true" diffuse=".35 .38 .42" castshadow="false"/>
<light pos="0 2 3" dir="0 -2 -3" directional="true" diffuse=".4 .4 .4" castshadow="false"/>
<camera name="hero" mode="fixed" pos="{numbers(camera)}" xyaxes="1 0 0 0 .55 .835" fovy="35"/>
<body name="mug" pos="0 0 .012">
<freejoint/>
<inertial pos="{numbers((cx, 0, cz))}" mass="{mass:.10g}" fullinertia="{numbers((ixx, iyy, izz, 0, ixz, 0))}"/>
<geom type="mesh" mesh="body_mesh" material="body_material" contype="0" conaffinity="0" mass="0" group="1"/>
<geom type="mesh" mesh="handle_mesh" material="handle_material" contype="0" conaffinity="0" mass="0" group="1"/>
{"".join(boxes)}
</body>
</worldbody>
</mujoco>
'''
    path = folder / "scene.xml"
    path.write_text(xml, encoding="utf-8")
    return path