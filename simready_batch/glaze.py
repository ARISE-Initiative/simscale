from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from PIL import Image


STYLES = ("speckle", "wave", "gingham", "floral", "gradient", "deco")
PALETTES = (
    ("earth", "cdb38e", "713f35", "7b8b72"),
    ("cobalt", "d5cbb1", "284979", "a67b49"),
    ("pastel", "d3bfbd", "73857b", "a36575"),
    ("jewel", "304f58", "c6a366", "985966"),
)


def _body(path):
    vertices, faces = [], []
    for line in path.read_text(encoding="utf-8").splitlines():
        fields = line.split()
        if not fields:
            continue
        if fields[0] == "v":
            vertices.append([float(value) for value in fields[1:4]])
        elif fields[0] == "f":
            indices = [int(value.split("/")[0]) for value in fields[1:]]
            indices = [value - 1 if value > 0 else len(vertices) + value
                       for value in indices]
            faces.extend((indices[0], indices[index], indices[index + 1])
                         for index in range(1, len(indices) - 1))
    vertices = np.asarray(vertices, dtype=float)
    faces = np.asarray(faces, dtype=int)
    if not len(vertices) or not len(faces) or not np.isfinite(vertices).all():
        raise ValueError("Invalid body mesh")
    triangles = vertices[faces]
    area = np.cross(triangles[:, 1] - triangles[:, 0],
                    triangles[:, 2] - triangles[:, 0])
    unique, inverse = np.unique(vertices, axis=0, return_inverse=True)
    normals = np.zeros_like(unique)
    for corner in range(3):
        np.add.at(normals, inverse[faces[:, corner]], area)
    normals /= np.maximum(np.linalg.norm(normals, axis=1)[:, None], 1e-20)
    normals = normals[inverse]
    low, high = vertices.min(axis=0), vertices.max(axis=0)
    center = (low[:2] + high[:2]) / 2
    radial = vertices[:, :2] - center
    longitude = (np.arctan2(radial[:, 0], -radial[:, 1])
                 / (2 * np.pi) + .5) % 1
    height = (vertices[:, 2] - low[2]) / max(high[2] - low[2], 1e-20)
    output = ["v " + " ".join(format(value, ".17g") for value in vertex)
              for vertex in vertices]
    output.extend("vn " + " ".join(format(value, ".9g") for value in normal)
                  for normal in normals)
    for index, face in enumerate(faces):
        horizontal = longitude[face].copy()
        if np.ptp(horizontal) > .5:
            horizontal[horizontal < .5] += 1
        vertical = .1 + .8 * height[face]
        normal = area[index] / max(np.linalg.norm(area[index]), 1e-20)
        position = triangles[index].mean(axis=0)[:2] - center
        if np.dot(normal[:2], position) < -1e-10 or abs(normal[2]) > .9:
            horizontal[:] = .5
            vertical[:] = .04
        output.extend(f"vt {along:.9g} {up:.9g}"
                      for along, up in zip(horizontal, vertical))
        output.append("f " + " ".join(
            f"{vertex + 1}/{index * 3 + corner + 1}/{vertex + 1}"
            for corner, vertex in enumerate(face)))
    path.write_text("\n".join(output) + "\n", encoding="utf-8")


def _texture(path, rng, style, colors):
    base, ink, accent = colors
    horizontal, vertical = np.meshgrid(
        np.arange(1024) / 1024, (.9 - np.arange(512) / 511) / .8)
    rgb = np.broadcast_to(base, horizontal.shape + (3,)).copy()

    def paint(mask, color, strength=1):
        rgb[mask] = rgb[mask] * (1 - strength) + color * strength

    phase = rng.random()
    if style == "speckle":
        for index in range(160):
            along, up = rng.random(2)
            radius = rng.uniform(.001, .0045)
            distance = np.abs((horizontal - along + .5) % 1 - .5)
            mask = (distance / radius) ** 2 + (
                (vertical - up) / (radius * 2.5)) ** 2 < 1
            paint(mask, ink if index % 4 else accent, rng.uniform(.4, .85))
    elif style == "wave":
        rows = np.floor(vertical * 5)
        across = (horizontal * 8 + rows % 2 * .5 + phase) % 1 - .5
        rising = (vertical * 5) % 1
        radius = np.hypot(across * 2, rising)
        paint(np.abs(radius - .85) < .045, ink)
        paint(np.abs(radius - .63) < .018, accent)
        paint((np.abs(across) < .035) & (np.abs(rising - .30) < .045),
              accent)
    elif style == "gingham":
        across = (horizontal * 8 + .025 * np.sin(vertical * 6 * np.pi)
                  + phase) % 1
        rising = (vertical * 6 + .025 * np.sin(horizontal * 8 * np.pi)) % 1
        paint(across < .5, ink, .27)
        paint(rising < .5, ink, .27)
        paint((across < .5) & (rising < .5), ink, .25)
        paint((np.abs(across - .5) < .014)
              | (np.abs(rising - .5) < .014), accent, .55)
    elif style == "floral":
        rows = np.floor(vertical * 4)
        across = (horizontal * 7 + rows % 2 * .5 + phase) % 1 - .5
        rising = (vertical * 4) % 1 - .5
        radius = np.hypot(across, rising)
        angle = np.arctan2(rising, across)
        paint((np.abs(across + .04 * np.sin(rising * 9)) < .012)
              & (rising < 0) & (rising > -.40), accent)
        leaves = ((across - .12 + .5 * (rising + .24)) / .105) ** 2
        leaves += ((rising + .24) / .048) ** 2
        paint(leaves < 1, accent)
        paint(radius < .20 + .055 * np.cos(5 * angle + phase), ink)
        paint(radius < .045, base)
    elif style == "gradient":
        blend = np.clip(1 - vertical, 0, 1)
        blend = blend * blend * (3 - 2 * blend)
        rgb[:] = base * (1 - blend[..., None] * .82)
        rgb += ink * blend[..., None] * .82
        across = (horizontal * 10 + phase) % 1 - .5
        rising = (vertical * 5) % 1 - .5
        paint(np.abs(across) + np.abs(rising) < .065, accent, .8)
        paint((np.abs(across) < .006) & (np.abs(rising) < .17), accent, .5)
    else:
        across = np.abs((horizontal * 6 + phase) % 1 - .5)
        rising = np.abs((vertical * 4) % 1 - .5)
        diamond = across + rising * .7
        paint(np.abs(diamond - .36) < .024, ink)
        paint(np.abs(diamond - .25) < .013, accent)
        paint((across < .009) & (rising < .34), accent)
        paint(diamond < .065, ink)
    edge = np.minimum(vertical, 1 - vertical)
    paint((edge > .025) & (edge < .038), ink, .8)
    paint((edge > .050) & (edge < .056), accent, .8)
    grain = rng.normal(0, .85, horizontal.shape)
    grain += 1.2 * np.sin(2 * np.pi * horizontal * 3 + phase)
    grain += .6 * np.cos(2 * np.pi * horizontal * 17 + vertical * 9)
    rgb += grain[..., None]
    rgb[(vertical < 0) | (vertical > 1)] = base
    rgb[:, -1] = rgb[:, 0]
    Image.fromarray(np.clip(rgb, 0, 230).astype(np.uint8)).save(path)


def decorate(scene: Path, seed: int, style: str) -> dict:
    if style not in STYLES:
        raise ValueError(f"style must be one of {STYLES}")
    scene = Path(scene)
    rng = np.random.default_rng(int(seed) % (1 << 64))
    palette, *hexes = PALETTES[int(rng.integers(len(PALETTES)))]
    colors = np.array([[int(color[offset:offset + 2], 16)
                        for offset in (0, 2, 4)] for color in hexes], dtype=float)
    finish = str(rng.choice(("matte", "satin", "gloss")))
    specular, shininess = {
        "matte": (.07, .12), "satin": (.14, .30), "gloss": (.23, .48)
    }[finish]
    matched = bool(rng.integers(2))
    handle = 0 if matched else 1
    tree = ET.parse(scene)
    root = tree.getroot()
    asset = root.find("asset")
    if asset is None:
        raise ValueError("Scene has no asset section")

    def put(tag, name, **attributes):
        element = asset.find(f"{tag}[@name='{name}']")
        if element is None:
            element = ET.SubElement(asset, tag, name=name)
        element.attrib.update(attributes)

    _texture(scene.parent / "glaze.png", rng, style, colors)
    _body(scene.parent / "body.obj")
    put("texture", "glaze_texture", type="2d", file="glaze.png")
    common = dict(specular=str(specular), shininess=str(shininess))
    put("material", "glaze_body", texture="glaze_texture",
        texrepeat="1 1", texuniform="false", rgba="1 1 1 1", **common)
    put("material", "glaze_handle",
        rgba=" ".join(map(str, colors[handle] / 255)) + " 1", **common)
    for geom in root.findall(".//geom"):
        mesh = geom.get("mesh")
        if geom.get("contype") == "0" and mesh in ("body_mesh", "handle_mesh"):
            geom.set("material", "glaze_body" if mesh == "body_mesh"
                     else "glaze_handle")
    for light in root.findall(".//light"):
        light.set("diffuse", " ".join(
            str(float(value) * .76)
            for value in light.get("diffuse", ".7 .7 .7").split()))
    tree.write(scene, encoding="utf-8", xml_declaration=True)
    return dict(style=style, seed=int(seed), palette=palette,
                colors=dict(base="#" + hexes[0], motif="#" + hexes[1],
                            accent="#" + hexes[2], handle="#" + hexes[handle]),
                finish=finish, handle="matched" if matched else "contrasting",
                specular=specular, shininess=shininess, texture="glaze.png")