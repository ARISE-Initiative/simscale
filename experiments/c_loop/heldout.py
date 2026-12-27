from author import *
images=[Path('refs',r['id']+'.jpg') for r in json.loads(Path('refs/index.json').read_text())[6:]]
images.append(Path('families.jpg'))
agent("""No tools. Independent post-freeze audit only. First 2 photos are held-out real references, final contact sheet compares neutral renders from two versions grouped by seed. In Chinese <220 words compare geometry only: nearest seed and remaining differences for each reference, any visible improvement or regression. Avoid inferring physical results, do not overclaim coverage or suggest code changes. If image missing state so.""",'heldout.md',images)
