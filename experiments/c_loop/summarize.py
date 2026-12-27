import json,sys
from pathlib import Path
for name in sys.argv[1:]:
 p=Path(name)
 a=json.loads((p/'results.json').read_text())
 stats={'n':len(a)}
 for k in ['watertight','positive_volume','width_ok','peg_ok','table_ok','hang_ok','accepted']:
    stats[k]=sum(bool(r.get(k)) for r in a)
 stats['contact90']=sum(r.get('hang',{}).get('contact_fraction',0)>=0.9 for r in a)
 for k in ['aspect','taper','peg_mm','grasp_width_mm']:
    vals=[r[k] for r in a if k in r]
    if vals: stats[k]=[round(min(vals),3),round(max(vals),3)]
 print(name,stats)
 (p/'summary.json').write_text(json.dumps(stats,indent=2))
