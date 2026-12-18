import os, pickle,csv,sys
import numpy as np
from candidates import *
from scipy.special import logit
with open(BASE/'neural_examples.pkl','rb') as f:_,meta=pickle.load(f)
a=[]
for p in ['neural_scores.pkl','neural2_scores.pkl']:
 if (BASE/p).exists():
  with open(BASE/p,'rb') as f:sc=pickle.load(f)
  if len(sc)>2:sc=sc[1:]
  a.append(np.mean(sc[-4:],axis=0))
sc=np.mean(a,axis=0)
if (BASE/'scores.pkl').exists():
 with open(BASE/'scores.pkl','rb') as f:c=logit(np.clip(np.mean(pickle.load(f),axis=0),1e-6,1-1e-6))
 sc=.6*sc+.4*c
group=collections.defaultdict(list)
for i,m in enumerate(meta):
 if m[0]=='test':group[m[1]].append((float(sc[i]),m))
rows=read('test')
v=sys.argv[1]
low=float(sys.argv[2]);high=float(sys.argv[3])
for ri,g in sorted(group.items(),key=lambda x:-max(p for p,m in x[1])):
 row=rows[ri];msgs=row['messages']
 if row['vertical']!=v:continue
 g=sorted(g,key=lambda x:-x[0])
 if not low<=g[0][0]<high:continue
 seen=set(); top=[]
 for p,m in g:
  if m[4] in seen:continue
  top.append((round(p,2),m[4],m[6]));seen.add(m[4])
  if len(top)>=4:break
 ids=sorted(set([j for p,s,j in top[:3] if p>g[0][0]-2]))
 inds=set()
 for j in ids:inds.update(range(max(j-1,0),min(j+2,len(msgs))))
 if len(msgs)<=4:inds=set(range(len(msgs)))
 print(ri,top[:3],' | '.join(('S' if msgs[j]['side'] else 'B')+str(j)+':'+msgs[j]['text'][:260].replace('\n',' ') for j in sorted(inds)))
