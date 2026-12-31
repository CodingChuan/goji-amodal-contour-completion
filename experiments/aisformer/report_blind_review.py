import csv,json,statistics as st
from pathlib import Path
D=Path(__file__).resolve().parent; R=D/'results'; old=D.parents[2]/'draft5_cv_upgrade_v1/natural_blind_v2/results/adjudication'
def rows(f):return list(csv.DictReader(f.open(encoding='utf-8-sig')))
def key(r):return r['group'],r['id'],r['method']
def save(name,fields,values):
 with (R/name).open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.writer(f);w.writerow(fields.split());w.writerows(values)
base={key(r):int(r['final']=='Pass') for r in rows(old/'final.csv')}
assert len(base)==450
anchors=[];new={}
for filename in ['anchors','new']:
 for r in rows(R/(filename+'.csv')):
  k=key(r);v=int(r['final']);assert v==(sum(r[j]=='1' for j in 'ABC')>=2)
  if filename=='anchors':anchors.append([*k,base[k],v,int(v==base[k])])
  else:new[k]=v
print('anchor matches',sum(x[-1] for x in anchors),[x for x in anchors if not x[-1]])
save('anchor_check.csv','group id method prior current match',anchors)
assert len(new)==90 and len(anchors)==30
data={**base,**new}
lengths={key(r):(float(r['mae_px']),float(r['mape_pct'])) for r in rows(old/'accepted_per_image_lengths.csv')}
for r in rows(D.parents[1]/'aisformer_images.csv'):
 k=r['group'],r['id'],'AISFormer'
 if new.get(k):lengths[k]=float(r['mae']),float(r['mape'])
assert set(lengths)=={k for k,v in data.items() if v}
out=[]
for m in ['Ours','AISFormer','YOLOv8n-seg','SAM','U-Net (5ch)','ASPP-ResUNet']:
 assert {(g,i) for g,i,t in data if t==m}=={k[:2] for k in new}
 for g,n in [('natural_mild',50),('severe',40),('all',90)]:
  ks=[k for k in data if k[2]==m and g in ('all',k[0])];assert len(ks)==n
  ok=[k for k in ks if data[k]]
  out.append([m,g,n,len(ok),round(100*len(ok)/n,2),*[round(st.mean(lengths[k][j] for k in ok),4) if ok else '' for j in (0,1)]])
  if g=='all':print(out[-1])
save('six_methods.csv','method group n passed pct accepted_mae_px accepted_mape_pct',out)
save('six_methods_per_image.csv','group id method final accepted_mae_px accepted_mape_pct',[[*k,v,*lengths.get(k,['',''])] for k,v in sorted(data.items())])
print([(i,base[g,i,'Ours']) for (g,i,m),v in new.items() if v])
