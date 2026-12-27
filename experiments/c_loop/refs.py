from concurrent.futures import ThreadPoolExecutor
import urllib.request as u,re,html,json
from pathlib import Path
def get(url):
 return u.urlopen(u.Request(url,headers={'User-Agent':'Mozilla/5.0'}),timeout=20).read()
def one(slug):
 try:
  url='https://www.ikea.com/us/en/p/'+slug+'/'
  page=get(url).decode()
  img=html.unescape(re.search(r'<meta[^>]+property="og:image"[^>]+content="([^"]+)',page)[1])
  assert img.startswith('https://www.ikea.com/')
  data=get(img)
  path=Path('refs',slug+'.jpg');path.write_bytes(data)
  print(slug,len(data))
  return dict(id=slug,url=url,image=img)
 except Exception as e: print(slug,str(e))
Path('refs').mkdir(exist_ok=True)
with ThreadPoolExecutor(6) as ex:
 rows=list(filter(None,ex.map(one,'vaerdera-mug-white-10277366 tobisfisk-mug-blue-lilac-90603685 faergrik-mug-dark-turquoise-80330563 dinera-mug-beige-60350646 batikbotia-mug-yellow-40594184 gladelig-mug-gray-70457152 faergklar-mug-glossy-beige-60479437 vaerdera-coffee-cup-and-saucer-white-60277463'.split())))
Path('refs/index.json').write_text(json.dumps(rows,indent=2))
