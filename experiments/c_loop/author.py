import subprocess, sys, json, pathlib, re
from pathlib import Path
def agent(prompt, output, images=()):
    args=['codex','exec','--ephemeral','--skip-git-repo-check','-s','read-only','-c','model_provider=fyp_local','-m','ccs-sol/gpt-6.1-sol','-c','model_reasoning_effort=low','-c','web_search=disabled','-o',str(output)]
    for image in images: args.extend(['-i',str(image)])
    with open(str(output)+'.log','wb') as log:
        subprocess.run(args+['-'],input=prompt.encode(),stdout=log,stderr=log,check=True,timeout=600)
    return Path(output).read_text(encoding='utf8')
task="""You are the ONE generator author. No tools or file access. Work solely from supplied inputs. Category mug. Robot parallel gripper grasp and hanging on a horizontal peg. Target 100 diverse physically plausible household designs for MuJoCo. Infer morphology and structure yourself from real references. Never consult existing generators. """
refs=[Path('refs',item['id']+'.jpg') for item in json.loads(Path('refs/index.json').read_text())[:6]]
if __name__=='__main__':
    print(agent(task+'First inspect the six attached catalog photos in order. Briefly identify each by color and shape (flag missing images honestly). Design a coverage plan for a reusable generator including measurable shape dimensions, risks, and functional constraints. No implementation yet. Under 450 words.', 'plan.txt',refs))
