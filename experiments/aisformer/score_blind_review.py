import sys,json,csv,random,collections,math
from pathlib import Path
from build import page,unpack
D=Path(__file__).resolve().parent
O=D.parent/'review'
def read(w,p):
 v,keys=json.loads((D/f'key_{w}.json').read_text())
 with open(p,encoding='utf-8-sig',newline='') as f:
  rows=csv.reader(f)
  if next(rows)!=['review','token','decision','reviewer_id']:raise ValueError('unexpected CSV columns')
  out={};persons=set()
  for (version,t,x,n),(tok,i,g,m) in zip(rows,keys,strict=True):
   if not n.strip() or v!=version or t!=tok:raise ValueError('reviewer_id, token, or review version mismatch')
   persons.add(n.strip().casefold());out[g,i,m]={'pass':1,'fail':0,'uncertain':-1,'通过':1,'不通过':0,'无法确定':-1}[x]
  if len(persons)!=1 or len(out)!=len(keys):raise ValueError('inconsistent reviewer_id or duplicate item')
 return out,persons.pop()
def main(args):
 a,x=read('A',args[0]);b,y=read('B',args[1])
 if x==y or a.keys()!=b.keys() or len(a)!=120:raise ValueError('duplicate reviewer or mismatched response set')
 flags=sorted(k for k in a if a[k]!=b[k] or min(a[k],b[k])<0)
 random.Random(563072).shuffle(flags)
 c={}
 if flags:
  if len(args)==2:
   data,paths=unpack(O,D,'A')
   page('C',flags,data,paths,O,D)
   print('Items pending adjudication:',len(flags));return
  c,z=read('C',args[2])
  if z in (x,y) or list(c)!=flags:raise ValueError('adjudicator mismatch or incomplete item list')
 elif len(args)!=2:raise ValueError('No adjudication required')
 dest=D/'results';dest.mkdir(exist_ok=False)
 for role in ('new','anchors'):
  ks=sorted(k for k in a if (k[2]=='AISFormer')==(role=='new'))
  n=len(ks);na=sum(a[k]==1 for k in ks);nb=sum(b[k]==1 for k in ks)
  agree=sum((a[k]==1)==(b[k]==1) for k in ks)
  den=n*n-na*nb-(n-na)*(n-nb)
  stats=dict(n=n,agreement=agree/n,kappa=1-n*(n-agree)/den if den else None,flagged=sum(k in c for k in ks))
  with (dest/(role+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
   w=csv.writer(f);w.writerow('group id method A B C final'.split())
   for k in ks:w.writerow([*k,a[k],b[k],c.get(k,''),int(sum(v==1 for v in [a[k],b[k],c.get(k)])>=2)])
  (dest/(role+'.json')).write_text(json.dumps(stats))
if __name__=='__main__':main(sys.argv[1:])
