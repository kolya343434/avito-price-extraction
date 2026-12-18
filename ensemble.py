import os, pickle,csv,collections,sys
import numpy as np
from scipy.special import expit,logit
from candidates import *
BASE=Path(__file__).parent
VERTS=['Goods','Transport','Realty','Services']
with open(BASE/'neural_examples.pkl','rb') as f:_,meta=pickle.load(f)
val=read('val');test=read('test')
valgold={r['chat_id']:r['target'] for r in val}
vmeta=[(i,m) for i,m in enumerate(meta) if m[0]=='val']
def top(score,split):
    result={}
    for i,m in enumerate(meta):
        if m[0]!=split:continue
        cid=m[2];s=m[4];v=m[3];p=score[i]
        if cid not in result or p>result[cid][0]:result[cid]=(p,s,v)
    return result
def eval_top(result):
    vals={}
    for v in VERTS:
        pairs=[(r['target'],result.get(r['chat_id'],(-100,'NONE',v))) for r in val if r['vertical']==v]
        T=sum(a!='NONE' for a,b in pairs)
        # Work in logits. Grid threshold search and stable plateau selection.
        tab=[]
        for t in np.arange(-3,1.51,.05):
            P=sum(b[0]>=t for a,b in pairs); C=sum(a==b[1] and a!='NONE' and b[0]>=t for a,b in pairs)
            tab.append((2*C/(P+T),float(t),P,C))
        best=max(p[0] for p in tab)
        # Use the median of the near-optimal threshold band to avoid sensitivity to a single validation dialog.
        ts=[p[1] for p in tab if p[0]>=best-.004]
        threshold=float(np.median(ts))
        P=sum(b[0]>=threshold for a,b in pairs);C=sum(a==b[1] and a!='NONE' and b[0]>=threshold for a,b in pairs)
        vals[v]=(2*C/(P+T),threshold,P,T,C,best)
    return sum(x[0] for x in vals.values())/4,vals
def ensemble():
    choices=[]
    neural=[]
    for p in ['neural_scores.pkl','neural2_scores.pkl']:
        if not (BASE/p).exists():continue
        with open(BASE/p,'rb') as f:scores=pickle.load(f)
        if len(scores)>=4:scores=scores[1:]
        n=np.mean(scores[-4:],axis=0)
        neural.append(n)
        choices.append((p,n))
    n=np.mean(neural,axis=0)
    choices.append(('neural average',n))
    if (BASE/'scores.pkl').exists():
        with open(BASE/'scores.pkl','rb') as f:scores=pickle.load(f)
        c=logit(np.clip(np.mean(scores,axis=0),1e-6,1-1e-6))
        choices.append(('catboost',c))
        for w in [.2,.35,.5,.65,.8]:
            choices.append((f'{w:.2f} neural',w*n+(1-w)*c))
        # Averaging probabilities is a complementary way to combine the scores.
        for w in [.35,.5,.65]:
            p=w*expit(n)+(1-w)*expit(c)
            choices.append((f'{w:.2f} neural prob',logit(np.clip(p,1e-6,1-1e-6))))
    tables=[]
    for name,s in choices:
        f,vals=eval_top(top(s,'val'))
        print(name,round(f,5),{v:tuple(round(x,4) if isinstance(x,float) else x for x in vals[v]) for v in VERTS},flush=True)
        tables.append((f,name,s,vals))
    tables.sort(key=lambda t:t[0],reverse=True)
    f,name,s,vals=tables[0]
    print('SELECTED',name,f,vals,flush=True)
    pred=top(s,'test'); vp=top(s,'val')
    for split,rows,res in [('test',test,pred),('val',val,vp)]:
        with open(BASE/f'{split}_ensemble.csv','w',encoding='utf-8',newline='') as fout:
            w=csv.writer(fout);w.writerow(['chat_id','target_price'])
            for row in rows:
                t=vals[row['vertical']][1]
                p,s,v=res.get(row['chat_id'],(-100,'NONE',row['vertical']))
                w.writerow([row['chat_id'],s if p>=t else 'NONE'])
    return f,name,vals
if __name__=='__main__':ensemble()
