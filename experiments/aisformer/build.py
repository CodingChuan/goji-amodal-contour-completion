"""Read an existing masked review and prepare the adjudication page."""
import hashlib, json, random
from pathlib import Path
D = Path(__file__).resolve().parent

def sha(b):
 return hashlib.sha256(b).hexdigest()

def load(p):
 return json.loads(p.read_text())

def page(w,keys,photos,paths,out,keydir=D):
 rng=random.Random(577205+ord(w))
 ids=sorted(set(k[1] for k in keys));rng.shuffle(ids)
 task=[];links=[]
 for g,i,m in keys:
  t='%016x'%rng.getrandbits(64);links.append([t,i,g,m]);task.append([t,ids.index(i),paths[g,i,m]])
 pack=json.dumps([[photos[i] for i in ids],task],separators=(',',':'))
 v=w+'-s1-'+sha(pack.encode())[:12]
 tpl=(D/'template.html').read_text().replace('max=450','max='+str(len(keys))).replace('i/90','i/40').replace("+' / 5 轮","+' / "+str((len(keys)+39)//40)+" 轮").replace('同一目标会在不同轮次出现','同一目标可能重复出现')
 (out/f'Review_{w}.html').write_text(tpl.replace('__VER__',v).replace('__PACK__',pack))
 (keydir/f'key_{w}.json').write_text(json.dumps([v,links]))
def unpack(folder,keydir,w):
 v,ks=load(keydir/f'key_{w}.json')
 html=(folder/f'Review_{w}.html').read_text();pack=html.split('[photos,tasks]=')[1].split(', $=id=>')[0]
 assert v in html and v.endswith(sha(pack.encode())[:12])
 imgs,ts=json.loads(pack); photos={};paths={}
 for (t,i,g,m),(u,j,p) in zip(ks,ts,strict=True):
  assert t==u and photos.get(i,imgs[j])==imgs[j] and (g,i,m) not in paths
  photos[i]=imgs[j]
  paths[g,i,m]=p
 return photos,paths
