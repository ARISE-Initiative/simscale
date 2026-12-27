import sys, pathlib, json, traceback, math, types
from pathlib import Path
import numpy as np, trimesh, mujoco
from PIL import Image, ImageDraw
import probes,fixtures
sys.path.append(str(Path(__file__).resolve().parents[2]/'simready_batch'))
import mj_test
sys.modules['mj_batch']=types.ModuleType('mj_batch')
import compare
out=Path(sys.argv[1])
sys.path.insert(0,str(out.resolve()))
import mug
compare.OUT=out
rows=[]
checks=['watertight','positive_volume','width_ok','peg_ok','table_ok','hang_ok']
n=int(sys.argv[2])
tiles=min(12,n)
sheet=Image.new('RGB',(1200,224*((tiles+2)//3)),'#1b212a')
def save(file,obj):
    file.write_text(json.dumps(obj,default=lambda x:x.tolist(),allow_nan=False,indent=1))
for i in range(n):
    seed=311+i
    rec=dict(seed=seed,id=f'{i:04}',group='C')
    rows.append(rec)
    try:
        body,handle,params=mug.build(seed)
        rec['params']=params
        rec.update(probes.probe(body,handle))
        compare.adapt([(m.vertices,m.faces) for m in [body,handle]],rec)
        scene=rec['scene']
        model=mujoco.MjModel.from_xml_path(scene)
        rec['table']=mj_test.test(model)
        rec['table_ok']=rec['table']['pass']
        if rec['peg_ok']:
            rec['hang']=fixtures.hang(scene,body,handle,rec['peg_center_xz_m'])
            rec['hang_ok']=rec['hang']['hang_ok']
        if i<tiles:
            d=mujoco.MjData(model)
            mujoco.mj_step(model,d,nstep=1000)
            mujoco.mj_forward(model,d)
            with mujoco.Renderer(model,512,512) as renderer:
                for j,angle in enumerate([0,-55]):
                    if j:
                        d.qpos[3:7]=[math.cos(math.radians(angle/2)),0,0,math.sin(math.radians(angle/2))]
                        mujoco.mj_forward(model,d)
                    renderer.update_scene(d,camera='hero')
                    img=Image.fromarray(renderer.render())
                    img.save(out/f'{seed}-{j}.png')
                    x,y=i%3*400,i//3*224
                    sheet.paste(img.resize((198,198)),(x+200*j,y))
            ImageDraw.Draw(sheet).text((x+6,y+201),f"seed {seed}   peg {rec['peg_mm']:.1f} mm   hang {rec.get('hang_ok',False)}",fill='white')
    except Exception as e:
        rec['error']=str(e)
        if i<2: traceback.print_exc()
    rec['accepted']=all(rec.get(k) for k in checks) and 'error' not in rec
    if i%10==0:print(i,rec.get('hang'),rec.get('error'),flush=True)
sheet.save(out/'sheet.jpg',quality=91)
save(out/'results.json',rows)
report=dict(total=n,passed={k:sum(bool(r.get(k)) for r in rows) for k in checks+['accepted']},metrics={},failures=[])
for k in ['height_mm','aspect','taper','peg_mm','grasp_width_mm','handle_reach_mm','mass_kg']:
    v=[r[k] for r in rows if k in r]
    if v:report['metrics'][k]=np.round(np.percentile(v,[0,50,100]),4).tolist()
for r in rows:
    if not r['accepted']:
        report['failures'].append([r['seed'],[k for k in checks if not r.get(k)],r.get('error') or r.get('hang',{}).get('error')])
report['failures']=report['failures'][:12]
save(out/'feedback.json',report)
print(report['passed'])
