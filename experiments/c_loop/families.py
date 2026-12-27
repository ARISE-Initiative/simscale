import json,sys,math
import mujoco
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
import numpy as np
dirs=list(map(Path,sys.argv[1:]))
groups=[json.loads((p/'results.json').read_text()) for p in dirs]
sheet=Image.new('RGB',(292*len(groups)*2,318*5),'#15202b')
pen=ImageDraw.Draw(sheet)
try: font=ImageFont.truetype('DejaVuSans.ttf',14)
except OSError: font=ImageFont.load_default()
for slot,i in enumerate(list(range(4,90,10))+[94]):
    for col,(p,rows) in enumerate(zip(dirs,groups)):
        r=rows[i]
        x=(slot%2*len(groups)+col)*292
        y=slot//2*318
        pen.text((x+8,y+288),f"{p.name} / {r['seed']}   {r.get('params',{}).get('family','')}",fill='white',font=font)
        if 'scene' not in r: continue
        m=mujoco.MjModel.from_xml_path(r['scene'])
        d=mujoco.MjData(m)
        mujoco.mj_step(m,d,nstep=1000)
        mujoco.mj_forward(m,d)
        with mujoco.Renderer(m,640,640) as ren:
            ren.update_scene(d,camera='hero')
            im=Image.fromarray(ren.render())
            im.save(p/f"family-{r['seed']}.png")
            sheet.paste(im.resize((284,284)),(x+4,y))
sheet.save('families.jpg',quality=92)
