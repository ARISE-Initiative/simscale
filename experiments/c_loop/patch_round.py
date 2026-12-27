from author import *
prev,dest=map(Path,sys.argv[1:3])
dest.mkdir(exist_ok=True)
old=(prev/'mug.py').read_text(encoding='utf8')
prompt=task+"""
You wrote this generator. Inspect attached multiview sheet from your own previous run, feedback metrics (min/median/max) and original real-photo coverage plan. Each pair is a seed from 311 up. Improve your actual geometry SOURCE. Resolve real failures, preserve variety and real reference coverage. Hang probe = planar XZ proxy freed around horizontal rod radius 6 mm at largest opening, after 2s requires sustained contact, low speed and COM below rod. A swinging mug may still be on peg. Do not game thresholds, reject difficult samples, change tests, or special-case seeds. Focus on geometry. Return only valid JSON {"observations":"visual critique with concrete seed IDs","edits":[{"old":"exact unique substring","new":"replacement"}]} under 1500 tokens. Keep same API; avoid rewriting unchanged functions. No markdown.
"""+Path('plan.txt').read_text(encoding='utf8')+'\n'+(prev/'feedback.json').read_text()+'\n'+old
(dest/'prompt.txt').write_text(prompt,encoding='utf8')
reply=agent(prompt,dest/'response.txt',[prev/'sheet.jpg'])
data=json.loads(reply[reply.index('{'):reply.rindex('}')+1])
new=old
for e in data['edits']:
    if new.count(e['old'])!=1: raise ValueError(e['old'])
    new=new.replace(e['old'],e['new'])
assert new!=old
compile(new,'mug.py','exec')
(dest/'mug.py').write_text(new,encoding='utf8')
print(data['observations'])
