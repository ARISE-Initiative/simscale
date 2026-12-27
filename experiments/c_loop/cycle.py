"""Single FYP author: reference plan -> source -> fixed tools -> source patch."""
import argparse,subprocess,sys,json,hashlib,os
from pathlib import Path

def run(*parts,evaluate=False):
    env=os.environ.copy()
    if evaluate:
        for key in list(env):
            if any(s in key.upper() for s in ('TOKEN','SECRET','PASSWORD','API_KEY','FYP','CODEX')):
                env.pop(key)
    subprocess.run([sys.executable,*map(str,parts)],check=True,env=env)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--rounds',type=int,default=2,choices=range(2,6))
    p.add_argument('--name',default='v')
    p.add_argument('--count',type=int,default=100)
    p.add_argument('--local-worker',action='store_true',help='Only in a disposable isolated environment. Executes generated source.')
    a=p.parse_args()
    if not Path('plan.txt').exists():run('author.py')
    prev=None
    history=[]
    for i in range(1,a.rounds+1):
        dest=Path(f'{a.name}{i}')
        if not dest.exists():
            if prev:run('patch_round.py',prev,dest)
            else:run('revise.py',dest)
        src=dest/'mug.py'
        if not src.exists():raise RuntimeError('Incomplete model response; inspect '+str(dest))
        sha=hashlib.sha256(src.read_bytes()).hexdigest()
        if prev and src.read_bytes()==(prev/'mug.py').read_bytes():raise RuntimeError('No source change')
        if not (dest/'feedback.json').exists():
            if a.local_worker:
                run('evaluate.py',dest,a.count,evaluate=True)
            else:
                print('External worker: python evaluate.py',dest,a.count)
                print('Return feedback.json and sheet.jpg to this folder, then resume.')
                return
        report=json.loads((dest/'feedback.json').read_text())
        if report['total']!=a.count:raise ValueError('Count mismatch')
        print(dest,sha,report['passed'])
        history.append(dict(version=str(dest),sha256=sha,report=report))
        Path(a.name+'-history.json').write_text(json.dumps(history,indent=2))
        if prev and report['passed']['accepted']==report['total']:break
        prev=dest
if __name__=='__main__':main()
