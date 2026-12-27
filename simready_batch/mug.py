#!/usr/bin/env python3
"""SimReady procedural mug batch generator (stdlib only)."""
import argparse, json, math, os, random, sys, tempfile

DENSITY = 2300.0
GEN = "simready_batch.mug/1.0"


def f(v): return f"{v:.6g}"
def v3(p): return "(" + ", ".join(f(c) for c in p) + ")"
def arr(ps): return "[" + ", ".join(v3(p) for p in ps) + "]"
def iarr(xs): return "[" + ", ".join(str(x) for x in xs) + "]"


def sample_params(rng):
    H = rng.uniform(0.08, 0.12)
    R = rng.uniform(0.035, 0.05)
    p = dict(height=H, radius=R, wall=rng.uniform(0.003, 0.006), bottom=rng.uniform(0.004, 0.008),
             handle_tube=rng.uniform(0.0035, 0.0065), handle_reach=rng.uniform(0.014, 0.035),
             handle_half_span=H * rng.uniform(0.22, 0.33), handle_center=H * rng.uniform(0.48, 0.55),
             segments=rng.choice([32, 40, 48]), collision_segments=rng.choice([16, 20, 24]),
             stripes=rng.randint(0, 4), base_color=[rng.uniform(0.5, 1.0) for _ in range(3)],
             stripe_color=[rng.uniform(0.0, 0.6) for _ in range(3)], roughness=rng.uniform(0.15, 0.6),
             metallic=rng.choice([0.0, 0.0, 0.3]), clearcoat=rng.uniform(0.0, 1.0))
    out = {}
    for k, v in p.items():
        out[k] = round(v, 6) if isinstance(v, float) else [round(c, 6) for c in v] if isinstance(v, list) else v
    return out


def handle_path(p, n):
    R, t, c = p["radius"], p["wall"], p["handle_reach"]
    a, zc = p["handle_half_span"], p["handle_center"]
    x0 = R - 0.5 * t
    cx = c + R - x0
    ths = [math.pi * (i / n - 0.5) for i in range(n + 1)]
    return [(x0 + cx * math.cos(th), zc + a * math.sin(th)) for th in ths]


def stripe_color(p, r, z):
    H = p["height"]
    if p["stripes"] > 0 and r >= p["radius"] - 1e-9 and 0.15 * H < z < 0.85 * H:
        band = int((z - 0.15 * H) / (0.7 * H) * (2 * p["stripes"] + 1))
        if band % 2 == 1:
            return tuple(p["stripe_color"])
    return tuple(p["base_color"])


def body_mesh(p, rows=24):
    R, H, t, b, S = p["radius"], p["height"], p["wall"], p["bottom"], p["segments"]
    prof = [(0.0, 0.0), (R, 0.0)] + [(R, H * k / rows) for k in range(1, rows + 1)] + [(R - t, H)]
    prof += [(R - t, b + (H - b) * k / rows) for k in range(rows - 1, -1, -1)] + [(0.0, b)]
    pts, cols, rings = [], [], []
    for r, z in prof:
        ring = []
        for j in range(1 if r < 1e-9 else S):
            a = 2 * math.pi * j / S
            ring.append(len(pts))
            pts.append((r * math.cos(a), r * math.sin(a), z))
            cols.append(stripe_color(p, r, z))
        rings.append(ring)
    cnt, idx = [], []
    for A, B in zip(rings, rings[1:]):
        for j in range(S):
            k = (j + 1) % S
            if len(A) == 1:
                cnt.append(3); idx += [A[0], B[k], B[j]]
            elif len(B) == 1:
                cnt.append(3); idx += [A[j], A[k], B[0]]
            else:
                cnt.append(4); idx += [A[j], A[k], B[k], B[j]]
    return pts, cnt, idx, cols


def handle_mesh(p, n=24, K=12):
    path, hr = handle_path(p, n), p["handle_tube"]
    pts = []
    for i, (x, z) in enumerate(path):
        xa, za = path[max(i - 1, 0)]
        xb, zb = path[min(i + 1, n)]
        L = math.hypot(xb - xa, zb - za)
        nx, nz = -(zb - za) / L, (xb - xa) / L
        for j in range(K):
            a = 2 * math.pi * j / K
            pts.append((x + hr * math.cos(a) * nx, hr * math.sin(a), z + hr * math.cos(a) * nz))
    cnt, idx = [], []
    for i in range(n):
        for j in range(K):
            k = (j + 1) % K
            cnt.append(4); idx += [i * K + j, (i + 1) * K + j, (i + 1) * K + k, i * K + k]
    # Close the two ends inside the wall.
    cnt.extend([K, K])
    idx.extend(range(K))
    idx.extend(reversed(range(n*K, (n+1)*K)))
    return pts, cnt, idx, [tuple(p["base_color"])] * len(pts)


def collision_boxes(p):
    R, H, t, b, N, hr = p["radius"], p["height"], p["wall"], p["bottom"], p["collision_segments"], p["handle_tube"]
    boxes = []
    for k in range(N):
        a = 2 * math.pi * k / N
        rc = R - t / 2
        boxes.append(("wall", (rc * math.cos(a), rc * math.sin(a), b + (H - b) / 2), (t / 2, R * math.tan(math.pi / N), (H - b) / 2), "Z", a))
        boxes.append(("base", (R / 2 * math.cos(a), R / 2 * math.sin(a), b / 2), (R / 2, R * math.tan(math.pi / N), b / 2), "Z", a))
    path = handle_path(p, 8)
    for (xa, za), (xb, zb) in zip(path, path[1:]):
        L = math.hypot(xb - xa, zb - za)
        boxes.append(("handle", ((xa + xb) / 2, 0.0, (za + zb) / 2), (L / 2 + 0.5 * hr, hr, hr), "Y", math.atan2(-(zb - za), xb - xa)))
    return boxes


def rot(axis, ang):
    c, s = math.cos(ang), math.sin(ang)
    return ((c, -s, 0.0), (s, c, 0.0), (0.0, 0.0, 1.0)) if axis == "Z" else ((c, 0.0, s), (0.0, 1.0, 0.0), (-s, 0.0, c))


def box_dist(pt, c, h, M):
    d = [pt[i] - c[i] for i in range(3)]
    q = [sum(M[r][col] * d[r] for r in range(3)) for col in range(3)]
    return math.sqrt(sum(max(abs(q[i]) - h[i], 0.0) ** 2 for i in range(3)))


def validate(p, boxes, peg_r, margin):
    """Independent clearance check computed only from collision proxy geometry."""
    need = peg_r + margin
    R, H, b, zc = p["radius"], p["height"], p["bottom"], p["handle_center"]
    prep = [(tag, c, h, rot(ax, ang)) for tag, c, h, ax, ang in boxes]

    def dist(pt, tags=None):
        return min(box_dist(pt, c, h, M) for tag, c, h, M in prep if tags is None or tag in tags)

    errs, m = [], {"required": round(need, 6)}

    def fail(code, check, measured, required, loc, hint):
        errs.append({"code": code, "check": check, "measured": None if measured is None else round(measured, 6),
                     "required": required, "location": [round(v, 6) for v in loc], "hint": hint})
    path = handle_path(p, 8)
    # Each adjacent pair must contain its shared path point, proving overlap.
    handles = [item for item in prep if item[0] == "handle"]
    if len(handles) != len(path)-1 or any(
        box_dist((x, 0, z), center, half, matrix) > 1e-9
        for i, (_, center, half, matrix) in enumerate(handles)
        for x, z in path[i:i+2]
    ):
        fail("HANDLE_DISCONNECTED", "collision_chain", None, 0, (R, 0, zc),
             "ensure all handle collision segments meet at path joints")
    for x, z in (path[0], path[-1]):
        d = dist((x, 0.0, z), ("wall",))
        if d > 1e-9:
            fail("HANDLE_DETACHED", "handle_attachment", d, 0.0, (x, 0.0, z), "embed handle ends into wall")
    for pt in ((0.0, 0.0, b / 2), (0.5 * R, 0.0, b / 2)):
        if dist(pt, ("base",)) > 1e-9:
            fail("BOTTOM_MISSING", "bottom_closure", dist(pt, ("base",)), 0.0, pt, "add base collision")
    ys = (-0.5 * R, 0.0, 0.5 * R)
    xmax = max(c[0] + math.sqrt(sum(v * v for v in h)) for _, c, h, _, _ in boxes) + 0.01
    step = 0.0005
    xs = [0.5 * R + i * step for i in range(int((xmax - 0.5 * R) / step) + 1)]
    ds = [min(dist((x, y, zc)) for y in ys) for x in xs]
    zero = [d < 1e-9 for d in ds]
    hole, i = None, 0
    while i < len(xs):
        if i > 0 and not zero[i] and zero[i - 1]:
            j = i
            while j < len(xs) and not zero[j]:
                j += 1
            if j < len(xs) and xs[i] > 0.9 * R:
                hole = (i, j)
                break
            i = j
        else:
            i += 1
    if hole is None:
        m["handle_hole_clearance"] = None
        fail("HANDLE_NOT_CLOSED", "handle_peg", None, round(need, 6), (R, 0.0, zc), "handle must form closed loop with wall")
    else:
        k = max(range(*hole), key=lambda q: ds[q])
        m["handle_hole_clearance"] = round(ds[k], 6)
        if ds[k] < need:
            fail("HANDLE_PEG_CLEARANCE", "handle_peg", ds[k], round(need, 6), (xs[k], 0.0, zc),
                 "increase handle_reach/handle_half_span or decrease handle_tube or peg radius")
    z0 = b + need + 1e-3
    if z0 >= H:
        m["cavity_clearance"] = None
        fail("CAVITY_TOO_SHALLOW", "cavity_peg", H - b, round(need, 6), (0.0, 0.0, H), "increase height")
    else:
        cav = min(dist((0.0, 0.0, z0 + (H - z0) * k / 8)) for k in range(9))
        m["cavity_clearance"] = round(cav, 6)
        if cav < need:
            fail("CAVITY_PEG_CLEARANCE", "cavity_peg", cav, round(need, 6),
                 (0.0, 0.0, z0), "increase radius or reduce wall thickness")
    return errs, m


def write_usda(path, params, boxes):
    meshes = [("Body", body_mesh(params)), ("Handle", handle_mesh(params))]
    points = [point for _, mesh in meshes for point in mesh[0]]
    lower = tuple(min(point[axis] for point in points) for axis in range(3))
    upper = tuple(max(point[axis] for point in points) for axis in range(3))
    size = dict(zip(("x", "y", "z"), (upper[axis] - lower[axis] for axis in range(3))))
    radius, height, wall, bottom = (params[key] for key in ("radius", "height", "wall", "bottom"))
    route = handle_path(params, 64)
    length = sum(math.hypot(end[0] - start[0], end[1] - start[1])
                 for start, end in zip(route, route[1:]))
    mass = DENSITY * math.pi * (
        radius**2 * bottom + (radius**2 - (radius - wall)**2) * (height - bottom)
        + params["handle_tube"]**2 * length)
    text = f'''#usda 1.0
(
    defaultPrim = "Mug"
    metersPerUnit = 1
    upAxis = "Z"
)
def Xform "Mug" (
    prepend apiSchemas = ["PhysicsRigidBodyAPI", "PhysicsMassAPI"]
) {{
    bool physics:rigidBodyEnabled = true
    float physics:mass = {f(mass)}
'''
    for name, (vertices, counts, indices, colors) in meshes:
        text += f'''
    def Mesh "{name}" (
        prepend apiSchemas = ["MaterialBindingAPI"]
    ) {{
        point3f[] points = {arr(vertices)}
        int[] faceVertexCounts = {iarr(counts)}
        int[] faceVertexIndices = {iarr(indices)}
        token subdivisionScheme = "none"
        bool doubleSided = true
        color3f[] primvars:displayColor = {arr(colors)} (
            interpolation = "vertex"
        )
        rel material:binding = </Mug/Material>
    }}
'''
    for index, (tag, center, half, axis, angle) in enumerate(boxes):
        text += f'''
    def Cube "{tag}_{index}" (
        prepend apiSchemas = ["PhysicsCollisionAPI"]
    ) {{
        double size = 2
        bool physics:collisionEnabled = true
        token visibility = "invisible"
        double3 xformOp:translate = {v3(center)}
        float xformOp:rotate{axis} = {f(math.degrees(angle))}
        double3 xformOp:scale = {v3(half)}
        uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:rotate{axis}", "xformOp:scale"]
    }}
'''
    text += f'''
    def Material "Material" {{
        token outputs:surface.connect = </Mug/Material/Surface.outputs:surface>
        def Shader "Reader" {{
            uniform token info:id = "UsdPrimvarReader_float3"
            string inputs:varname = "displayColor"
            float3 outputs:result
        }}
        def Shader "Surface" {{
            uniform token info:id = "UsdPreviewSurface"
            color3f inputs:diffuseColor.connect = </Mug/Material/Reader.outputs:result>
            float inputs:roughness = {f(params["roughness"])}
            float inputs:metallic = {f(params["metallic"])}
            float inputs:clearcoat = {f(params["clearcoat"])}
            token outputs:surface
        }}
    }}
}}
'''
    with open(path, "w", encoding="utf-8") as stream:
        stream.write(text)
    return size, mass


def write_json(path, value):
    with open(path, "w", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def generate(out, count, seed):
    if count < 1:
        raise ValueError("--count must be positive")
    rng, assets, sizes = random.Random(seed), [], {}
    os.makedirs(out, exist_ok=True)
    if os.listdir(out):
        raise ValueError("Use a new or empty output directory")
    for index in range(count):
        name = f"mug_{index:04d}"
        history = []
        for attempt in range(1, 33):
            params = sample_params(rng)
            boxes = collision_boxes(params)
            errors, metrics = validate(params, boxes, 0.003, 0.001)
            if not errors:
                break
            history.append({"attempt": attempt, "parameters": params, "errors": errors})
        record = dict(id=name, attempts=attempt, errors=errors, metrics=metrics,
                      parameters=params, rejected_attempts=history, status="failed")
        if not errors:
            relative = f"Mug/{name}/{name}.usda"
            destination = os.path.join(out, "Mug", name)
            try:
                os.makedirs(os.path.dirname(destination), exist_ok=True)
                pending = destination + ".partial"
                os.mkdir(pending)
                size, mass = write_usda(os.path.join(pending, name + ".usda"), params, boxes)
                size_record = {"size": size, "units": "meters"}
                write_json(os.path.join(pending, "asset_size.json"), size_record)
                os.rename(pending, destination)
                sizes[name] = size_record
                record.update(status="ready", path=relative, mass_kg=mass, size=size)
            except OSError as exc:
                record["errors"] = [{"code": "WRITE_FAILED", "message": str(exc)}]
        else:
            record["errors"] = errors + [{"code": "RETRY_EXHAUSTED", "limit": 32}]
        assets.append(record)
    manifest = dict(generator=GEN, seed=seed, count=count, assets=assets)
    write_json(os.path.join(out, "manifest.json"), manifest)
    write_json(os.path.join(out, "asset_size.json"), sizes)
    return manifest


def self_test(seed):
    with tempfile.TemporaryDirectory() as directory:
        manifest = generate(directory, 1, seed)
        record = manifest["assets"][0]
        assert record["status"] == "ready", record["errors"]
        assert all(value > 0 for value in record["size"].values())
        params = record["parameters"]
        broken = collision_boxes(params)
        broken.pop(-4)
        assert any(e["code"] == "HANDLE_DISCONNECTED" for e in validate(params, broken, .003, .001)[0])
        errors, metrics = validate(params, collision_boxes(params), 1.0, 0.001)
        assert errors and "required" in metrics
        with open(os.path.join(directory, record["path"]), encoding="utf-8") as stream:
            text = stream.read()
        for required in ("PhysicsMassAPI", "PhysicsRigidBodyAPI", "PhysicsCollisionAPI",
                         'visibility = "invisible"', 'interpolation = "vertex"',
                         "UsdPreviewSurface", "UsdPrimvarReader_float3"):
            assert required in text, required
        with open(os.path.join(directory, "asset_size.json"), encoding="utf-8") as stream:
            assert json.load(stream)[record["id"]]["size"] == record["size"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="OUT")
    parser.add_argument("--count", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    try:
        if args.self_test:
            self_test(args.seed)
            print(json.dumps({"self_test": "passed"}))
            return 0
        manifest = generate(args.out, args.count, args.seed)
        print(json.dumps(manifest))
        return int(any(asset["status"] != "ready" for asset in manifest["assets"]))
    except Exception as exc:
        print(json.dumps({"errors": [{"code": "RUN_FAILED", "message": str(exc)}]}),
              file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
