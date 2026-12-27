# Procedural mug pilot

Run from the repository root with Python 3.10+ and a new output directory.

    python simready_batch/mug.py --self-test
    python simready_batch/mug.py --out objects-demo --count 100 --seed 311
    python simready_batch/verify_usd.py objects-demo 100

Generation uses the standard library. The last step needs usd-core and Python assertions enabled. Point the assets root at objects-demo. Each Mug instance includes a same-name USDA and asset_size.json. Inspect manifest.json for sampled parameters, metrics and rejected attempts. Ignore partial directories after I/O failures.

The sampler varies cup and handle dimensions, vertex-color bands and Preview Surface parameters. It checks a 3 mm radius peg with 1 mm margin at sampled positions and retries up to 32 times. A single external agent can inspect failures and revise the generator. No runtime LLM calls are made.

Geometric screening cannot prove a continuous insertion path or stable hanging. Mass assumes a uniform ceramic density and approximates handle overlap. Inertia and center of mass are left to the simulator. The two visual meshes intersect at their attachment. The independent USD check verifies each mesh separately, API declarations and dimensions. It does not run PhysX or render materials.

## Pilot results

Windows OpenUSD 26.11 and Linux OpenUSD 26.8 passed 12 assets at seed 42 with identical manifests after newline normalization. Linux seed 311 passed 100/100 on the first attempt, maximum size discrepancy 5.39e-9 m or less. Negative self-tests include a broken handle chain and an oversized peg. These results cover only the sampled parameter ranges.
