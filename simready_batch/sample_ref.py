import numpy as np
import manifold3d

import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path("src").resolve()))

import webgen_stubs
import webgen_runtime as R

R._patch_sdk()

from assetengine.loading import load_generator


def json_safe(value):
    if isinstance(value, np.generic):
        return json_safe(value.item())
    if isinstance(value, np.ndarray):
        return json_safe(value.tolist())
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    raise TypeError(f"Unsupported parameter type: {type(value).__name__}")


def main():
    count = int(sys.argv[1]) if len(sys.argv) > 1 else 100
    if count < 0:
        raise ValueError("Count must be non-negative")

    spec = load_generator(Path("src/generators/mug.py").resolve())
    output = Path("ref")
    output.mkdir(exist_ok=True)
    records = []
    failures = 0

    for index in range(count):
        seed = 311 + index
        record = {"id": index, "parameters": None, "seed": seed}
        R._REGISTRY.clear()
        try:
            sample = spec.sample(seed=seed)
            record["parameters"] = json_safe(sample.values)
            if index == 0:
                print("First sample parameter keys:", list(record["parameters"]))

            model = spec.build(sample.values)
            visuals = {visual.name: visual for visual in model.parts[0].visuals}
            arrays = {}
            for component, name in enumerate(("cup_body", "handle")):
                vertices, faces = R._geometry_arrays(visuals[name].geometry)
                arrays[f"v{component}"] = vertices
                arrays[f"f{component}"] = faces

            if index == 0:
                print("First sample array keys:", list(arrays))
                for component, name in enumerate(("cup_body", "handle")):
                    vertices = arrays[f"v{component}"]
                    print(
                        name,
                        "bounds:",
                        vertices.min(axis=0).tolist(),
                        vertices.max(axis=0).tolist(),
                    )

            np.savez(output / f"{index:04d}.npz", **arrays)
        except Exception as error:
            failures += 1
            record["error"] = f"{type(error).__name__}: {error}"
            print(f"FAIL id={index} seed={seed}: {record['error']}", flush=True)
        finally:
            R._REGISTRY.clear()
            records.append(record)

    (output / "records.json").write_text(
        json.dumps(records, indent=2, ensure_ascii=False, allow_nan=False),
        encoding="utf-8",
    )
    print(f"Saved {count - failures}/{count}; failures: {failures}", flush=True)


if __name__ == "__main__":
    main()