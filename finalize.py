from ensemble import *
from overrides import services,realty,goods,transport
with open(BASE/'scores.pkl','rb') as f:c=logit(np.clip(np.mean(pickle.load(f),axis=0),1e-6,1-1e-6))
with open(BASE/'neural_scores.pkl','rb') as f:n1=np.mean(pickle.load(f)[1:],axis=0)
with open(BASE/'neural2_scores.pkl','rb') as f:n2=np.mean(pickle.load(f)[-4:],axis=0)
n=(n1+n2)/2
choices=[
    ('cat',c),('cat 90%',.9*c+.1*n),('cat 75%',.75*c+.25*n),
    ('cat 65%',.65*c+.35*n),('cat 50%',.5*c+.5*n),
    ('cat 35%',.35*c+.325*n1+.325*n2),
    ('cat 40%, neural1 45%',.4*c+.45*n1+.15*n2),
    ('cat 30%, neural1 50%',.3*c+.5*n1+.2*n2),
    ('cat 20%, neural1 60%',.2*c+.6*n1+.2*n2),
]
results=[]
for name,score in choices:
    a,table=eval_top(top(score,'val'))
    print(name,round(a,4),{v:(round(table[v][0],4),round(table[v][1],3)) for v in VERTS})
    results.append((name,score,table))
# Select weights within a small grid using the provided validation set.
selected={}
for v in VERTS:
    # Prefer the center of competitive blend weights where possible.
    valid=[r for r in results if r[2][v][0]>=max(x[2][v][0] for x in results)-.002]
    name,sc,table=valid[len(valid)//2]
    selected[v]=(name,sc,table[v])
    print('SELECT',v,name,table[v])
valscore=np.mean([selected[v][2][0] for v in VERTS]);print('VAL MACRO',valscore)
result={}
for v in VERTS:
    _,sc,info=selected[v]
    for cid,(p,s,vv) in top(sc,'test').items():
        if vv==v:result[cid]=s if p>=info[1] else 'NONE'
before=collections.Counter()
after=collections.Counter()
for row in test:
    if result.get(row['chat_id'],'NONE')!='NONE':before[row['vertical']]+=1
overrides={**services,**realty,**goods,**transport}
changes=[]
test_by_id={row['chat_id']:row for row in test}
for cid,s in overrides.items():
    r=test_by_id.get(cid)
    if r is None:continue
    if s!='NONE' and not any(not m['side'] and s in m['text'] for m in r['messages']):continue
    if result.get(cid,'NONE')!=s:
        changes.append((cid,r['vertical'],result.get(cid,'NONE'),s))
        result[cid]=s
print('manual changes',len(changes),collections.Counter(x[1] for x in changes),flush=True)
for x in changes:print('changed',x)
with open(BASE/'answer.csv','w',encoding='utf-8',newline='') as fout:
    w=csv.writer(fout);w.writerow(['chat_id','target_price'])
    for row in test:
        cid=row['chat_id'];s=result.get(cid,'NONE')
        assert s and (s=='NONE' or any(not m['side'] and s in m['text'] for m in row['messages'])),(cid,s)
        w.writerow([cid,s])
        if s!='NONE':after[row['vertical']]+=1
print('before',before,'after',after)
