import os
os.environ['OMP_NUM_THREADS']='6'
os.environ['OPENBLAS_NUM_THREADS']='4'
import re, json, csv, math, sys, time, collections, pickle
from pathlib import Path
from candidates import *
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from catboost import CatBoostClassifier

SPLITS=['train','val','test']
PLACE=re.compile(r'<([A-Z_]+)(?:-#\d+)?>')
ESCAPE=re.compile(r'\\u[0-9a-fA-F]{4}')
DIGIT=re.compile(r'\d+')
WORD=re.compile(r'[а-яёa-z]+|N|[^\s]',re.I)
NUMWORD=dict(zip('один одну два две три четыре пять шесть семь восемь девять десять двадцать тридцать сорок пятьдесят шестьдесят семьдесят восемьдесят девяносто сто двести триста четыреста пятьсот шестьсот семьсот восемьсот девятьсот'.split(),[1,1,2,2,3,4,5,6,7,8,9,10,20,30,40,50,60,70,80,90,100,200,300,400,500,600,700,800,900]))
MONEY=re.compile(r'(?:млн|миллион|мил\b|лям|тыс|тыщ|тр\b|т\s*\.?\s*р|₽|руб|\d\s*[ткрkм]\b|евро|доллар|\$)',re.I)
PATTERNS={
'offer':r'предлож|предлага|готов|могу|можем|давайте|соглас|устро|рассмотр|интересу|пойдет|подойдет|подойдёт|устраива|смож|возмож|вариант|подум|надума|реальн',
'buy':r'забер|забир|купл|купить|купим|возьм|беру|берем|берём|приобр|забрать|отдад|отдашь|отдать|продад|продашь|продать|сдад|сдать|сним|сниму|забрал|оплач|закаж',
'deal':r'договор|договорим|уступ|торг|сторг|скид|накину|окончат|крайн|последн|миним|дешев|цен[ауеы]|стоимост|деньг|налич|на рук|встреч|оплат|безнал',
'budget':r'бюджет|максим|предел|потолок|рассчитыв|расчитыв|расч[её]т|располага|на рук|в наличии|имеется|есть только|не хватает|хватит|больше нет|найду|собрал|могу себе позвол|хотелось бы|планиру|доступн|укладыва|уложи|дорож[её]|дорого|дороговато|не потян',
'reject':r'дорого|дороговато|не устра|нет|не интерес|не подходит|отказ|не могу|не смогу|не готов|не продам|не отдам|без торга|не надо|не потян|не устро',
'discount':r'скид|скин|скинут|скинете|сброс|уступ|сбав|сниж|сниз|убав|подвин|минус|выч|сэконом',
'exchange':r'обмен|доплат|взаимозач|бартер|меняю|менять|трейд|trade|с моей|с вашей стороны',
'delivery':r'достав|пересыл|почт|транспортн|авито достав|курьер|отправ|комисси|перевод',
'other':r'другой|другую|другая|в магазине|магазин|новый стоит|новая стоит|на авито|в объявлен|у других|наш[её]л|видел|прода[её]тся|продают|покупал|покупали|брал|брал[аи]|взял|стоил',
'time':r'час|минут|секунд|день|дня|дней|недел|месяц|год|лет|утра|вечера|сегодня|завтра|вчера|врем[яени]|утром|вечером|числа|дат[ауе]',
'measure':r'кв\b|м²|м2\b|км\b|метр|сантим|мм\b|см\b|килограмм|кг\b|тонн|грамм|литр|л\.с|этаж|размер|дюйм|гб\b|gb\b|tb\b|дис[кц]|ширин|высот|длин|объем|пробег|мотор|двигател|модел|мощност|класс|кол[ -]?во|штук|человек|дет[ией]+|комнат|сот[окки]+',
'loan':r'ипотек|кредит|рассрочк|первонач|взнос|месячн|платеж|платёж|депозит|залог|коммунал|предоплат|аванс|сертифик|маткап|мат.кап',
'greet':r'здравств|привет|добры[йе]|доброе|доброго|доброй|салам|салям',
'price':r'руб|₽|тысяч|тыс\b|млн|миллион|лям|\d\s*[ткрkм]\b|\$',
'question':r'сколько|какая цена|какой бюджет|поч[её]м|какая стоимость|торг возмож|цена актуаль|цена окончатель|\?',
'accept':r'да|хорошо|соглас|договор|окей|устраивает|подходит|подойд[её]т|можно|давайте|пойдет|забирай|приезжа',
'for':r'\bза\b|\bдо\b|\bна\b|\bпо\b|\bв\b|\bот\b',
'maximum':r'\bдо\b|максим|потолок|край|предель|не больше|не более|больше не|всего|только',
'cash':r'налич|налом|\bнал\b|деньги|на рук|сумм',
'count':r'колич|шт\b|штук|штуч|пар[уы]|комплект|за один|за одну|кажд',
}
PATTERNS={k:re.compile(v,re.I) for k,v in PATTERNS.items()}

def clean(s):
    s=PLACE.sub(lambda m:' '+m[1].lower()+' ',s)
    s=ESCAPE.sub(' emoji ',s)
    s=DIGIT.sub('N',s.lower().replace('ё','е'))
    return re.sub(r'\s+',' ',s).strip()

def numval(s):
    digits=re.findall(r'\d+',s)
    ls=s.lower()
    if not digits:
        value=sum(NUMWORD.get(w,0) for w in re.findall(r'[а-яё]+',ls))
        if not value:value=1 if re.search('миллион|лям|тысяч|тыщ',ls) else 100 if 'сотк' in ls else 50 if 'полтин' in ls else 10 if 'десятк' in ls else 0
    else:
        first=digits[0]
        if len(digits)>1 and all(len(x)==3 for x in digits[1:]) and not re.search(r'[a-zа-яё]',ls[:ls.rfind(digits[-1])]):
            value=float(''.join(digits))
        elif len(digits)>1 and re.search(r'\d+[.,]\d+',ls):
            value=float(digits[0]+'.'+digits[1])
        else:value=float(first)
    scale=1
    if re.search(r'милл|млн|мил\b|лям|лимон|\d\s*м\b|\d\s*мл\b',ls):scale=1000000
    elif re.search(r'тыс|тыщ|тир|тыр|\d\s*[ткk]\b|\d\s*т\s*\.?\s*р|\d\s*тр\b',ls):scale=1000
    if not digits:return value,value*scale,scale
    if scale>1 and len(digits)>1 and re.search(r'[а-яё]\.?\s*\d',ls):
        value += float(digits[-1])/(1000 if scale==1000000 else 100)
    return value,value*scale,scale

def bucket(n):
    return math.log10(max(n,0)+1)
def matchcount(p,s):return len(p.findall(s))
def nearest_number(text):
    text=PLACE.sub(' ',ESCAPE.sub(' ',text))
    return [float(x.replace(',','.')) for x in re.findall(r'\d+(?:[.,]\d+)?',text) if len(x)<20]

def features(rows,trie,split):
    data=[]; texts=[]; meta=[]
    for ri,row in enumerate(rows):
        msgs=row['messages']; vert=row['vertical']; target=row.get('target','NONE')
        buyer_idx=[i for i,m in enumerate(msgs) if not m['side']]
        bs=[msgs[i]['text'] for i in buyer_idx]
        allbuyer=' '.join(bs)
        sellers=' '.join(m['text'] for m in msgs if m['side'])
        allbnums=nearest_number(allbuyer); allsnums=nearest_number(sellers)
        found={}
        for i in buyer_idx:
            found[i]=list(spans(msgs[i]['text'],trie))
        candidates=[(i,a,b,s) for i in buyer_idx for a,b,s in found[i]]
        if not candidates:continue
        parsed=[numval(s) for i,a,b,s in candidates]
        scales=[p[2] for p in parsed]
        counts=collections.Counter(s for i,a,b,s in candidates)
        shapes=collections.Counter(shape(s) for i,a,b,s in candidates)
        for ci,((i,a,b,s),(raw,value,scale)) in enumerate(zip(candidates,parsed)):
            msg=msgs[i]['text']; l=msg[:a]; r=msg[b:]
            prev=msgs[i-1]['text'] if i else ''
            nxt=msgs[i+1]['text'] if i+1<len(msgs) else ''
            ps=next((m['text'] for m in reversed(msgs[:i]) if m['side']),'')
            ns=next((m['text'] for m in msgs[i+1:] if m['side']),'')
            pb=next((m['text'] for m in reversed(msgs[:i]) if not m['side']),'')
            nb=next((m['text'] for m in msgs[i+1:] if not m['side']),'')
            cl=clean(l); cr=clean(r); cs=clean(s); cm=clean(msg)
            pl=clean(ps); nl=clean(ns); pbl=clean(pb); nbl=clean(nb)
            cprev=clean(prev); cnxt=clean(nxt)
            lw=re.findall(r'\w+|[^\w\s]',cl); rw=re.findall(r'\w+|[^\w\s]',cr)
            others=[j for j,(mi,x,y,z) in enumerate(candidates) if i!=mi or b<=x or a>=y]
            othernum=[parsed[j][0] for j in others]; otherval=[parsed[j][1] for j in others]
            samepos=[(x,y,z) for x,y,z in found[i] if x==a]
            overlap=[(x,y,z) for x,y,z in found[i] if x<b and y>a]
            prevnum=nearest_number(ps); nextnum=nearest_number(ns)
            nums=[allbnums,allsnums,prevnum,nextnum,othernum,otherval]
            d={
            'vertical':vert,'shape':shape(s),'norm':cs,'last':lw[-1] if lw else '_','last2':' '.join(lw[-2:]) or '_',
            'first':rw[0] if rw else '_','first2':' '.join(rw[:2]) or '_','leftchar':l[-1:].lower() or '_','rightchar':r[:1].lower() or '_',
            'prevlast':' '.join(pl.split()[-2:]) or '_','nextfirst':' '.join(nl.split()[:2]) or '_',
            'num_len':len(s),'ndigits':sum(ch.isdigit() for ch in s),'nspaces':sum(ch.isspace() for ch in s),'nletters':sum(ch.isalpha() for ch in s),
            'nnum':len(DIGIT.findall(s)),'length':len(msg),'clen':len(cm),'leftlen':len(l),'rightlen':len(r),
            'relpos':a/max(1,len(msg)),'endpos':b/max(1,len(msg)), 'msgidx':i,'msgfrac':i/max(1,len(msgs)-1),'endmsg':len(msgs)-1-i,
            'msgcount':len(msgs),'buyercount':len(buyer_idx),'buyersize':len(allbuyer),'sellersize':len(sellers),
            'count':len(candidates),'unique':len(counts),'count_msg':len(found[i]),'count_samepos':len(samepos),'count_overlap':len(overlap),
            'longest_diff':max(y-x for x,y,z in samepos)-(b-a),'max_overlap_diff':max(y-x for x,y,z in overlap)-(b-a),
            'dups':counts[s],'shape_dups':shapes[shape(s)],'inseller':int(s.lower() in sellers.lower()),'inprev':int(s.lower() in ps.lower()),'innext':int(s.lower() in ns.lower()),
            'raw':bucket(raw),'raw_int':int(raw==int(raw)),'scaled':bucket(value),'scale':bucket(scale),
            'trailing_zeros':len(s.rstrip(' .₽р'))-len(s.rstrip(' .₽р').rstrip('0')),
            'rounded':int(raw%10==0),'round100':int(raw%100==0),'round1000':int(raw%1000==0),
            'year_like':int(1900<=raw<=2030 and scale==1),'small':int(raw<10),'digit_start':int(s[0].isdigit()),'digit_end':int(s[-1].isdigit()),
            'ends_punct':int(s[-1] in '.,!?'),'space_left':int(not l or l[-1].isspace()),'space_right':int(not r or r[0].isspace()),
            'alpha_left':int(bool(l) and l[-1].isalpha()),'alpha_right':int(bool(r) and r[0].isalpha()),
            'special_left':int(l.count('<')>l.count('>')),'escaped_left':int(bool(re.search(r'\\u[0-9a-fA-F]{0,3}$',l))),
            'prevside':int(i>0 and msgs[i-1]['side']),'nextside':int(i+1<len(msgs) and msgs[i+1]['side']),
            'prevlen':len(prev),'nextlen':len(nxt),'nslen':len(ns),'pslen':len(ps),
            'left_only_greet':int(bool(re.fullmatch(r'(?:здравствуйте|добрый день|доброе утро|привет|добрый вечер|доброго времени суток|салам)[ ,!?.]*',cl))),
            'bare':int(not cl and not cr),'l_question':int('?' in l),'r_question':int('?' in r),
            'last_numeric':int(not re.search(r'\d',r)), 'first_numeric':int(not re.search(r'\d',l)),
            'range_left':int(bool(re.search(r'\d[.,\d]*\s*[-–—/]\s*$',l))),'range_right':int(bool(re.match(r'\s*[-–—/]\s*\d',r))),
            }
            for k,arr in enumerate(nums):
                lg=bucket(value if k==5 else raw)
                vals=[bucket(v) for v in arr]
                d[f'n{k}']=len(arr);d[f'max{k}']=max(vals,default=-1);d[f'min{k}']=min(vals,default=-1)
                d[f'gt{k}']=sum(v>lg+1e-6 for v in vals);d[f'lt{k}']=sum(v<lg-1e-6 for v in vals)
                d[f'eq{k}']=sum(abs(v-lg)<1e-6 for v in vals)
                d[f'near{k}']=min((abs(v-lg) for v in vals),default=10)
                d[f'nearunder{k}']=min((abs(v-lg) for v in vals if v>=lg),default=10)
            for name,p in PATTERNS.items():
                for label,t in [('l',l[-70:]),('r',r[:70]),('m',msg),('prev',ps),('next',ns),('pb',pb),('nb',nb),('ab',allbuyer),('as',sellers)]:
                    d[name+'_'+label]=min(matchcount(p,t),10)
            data.append(d)
            # Distinct text fields let the linear models learn cues and boundaries.
            # Candidate marker is preserved while other numeric patterns are normalized.
            ctx=cl[-100:]+' [candidate '+cs+'] '+cr[:100]
            texts.append((ctx, cl[-75:]+' ⟂', '⟂ '+cr[:75], cm[:400], pl[-220:], nl[:220],pbl[-150:],nbl[:150],vert+' '+ctx))
            meta.append((split,ri,row['chat_id'],vert,s,int(target!='NONE' and s==target),i,a,b))
        if ri and ri%4000==0:print(split,ri,'candidates',len(data),flush=True)
    return pd.DataFrame(data),texts,meta

def prepare():
    rows={s:read(s) for s in SPLITS}
    trie=trie_build(rows['train'])
    dfs=[]; text=[]; meta=[]
    for s in SPLITS:
        df,tx,mt=features(rows[s],trie,s)
        dfs.append(df);text.extend(tx);meta.extend(mt)
        print(s,len(mt),flush=True)
    df=pd.concat(dfs,ignore_index=True)
    with open(BASE/'features.pkl','wb') as f:pickle.dump((df,text,meta),f)
    return df,text,meta

def fit_sparse(tx,meta):
    groups=np.array([r[2] for r in meta]); labels=np.array([r[5] for r in meta]); tr=np.array([i for i,r in enumerate(meta) if r[0]=='train']); te=np.array([i for i,r in enumerate(meta) if r[0]!='train'])
    # Different context windows capture precise span boundaries and utterance semantics.
    configs=[
        ('local',[(0,'char',(2,5),1.0),(1,'char',(2,5),.8),(2,'char',(2,5),.8),(0,'word',(1,3),.65),(8,'word',(1,2),.6)]),
        ('dialog',[(0,'char',(3,5),1.0),(3,'char',(3,5),.65),(4,'char',(3,4),.45),(5,'char',(3,4),.65),(6,'char',(3,4),.25),(7,'char',(3,4),.3),(0,'word',(1,3),.75),(3,'word',(1,2),.35),(4,'word',(1,2),.35),(5,'word',(1,2),.45)]),
    ]
    outputs={}
    for name,config in configs:
        mats=[]
        for idx,analyzer,ngram,weight in config:
            v=TfidfVectorizer(analyzer=analyzer,ngram_range=ngram,min_df=3,max_features=130000,sublinear_tf=True,dtype=np.float32,
                             token_pattern=r'(?u)\b\w+\b|[^\w\s]' if analyzer=='word' else None)
            v.fit([tx[i][idx] for i in tr])
            X=v.transform([t[idx] for t in tx])*weight
            mats.append(X)
            print(name,idx,analyzer,X.shape,flush=True)
        X=sparse.hstack(mats,format='csr');del mats
        for C in [3,20]:
            score=np.zeros(len(meta))
            for itr,ival in GroupKFold(5).split(tr,labels[tr],groups[tr]):
                model=LogisticRegression(C=C,max_iter=300,solver='liblinear',random_state=42)
                model.fit(X[tr[itr]],labels[tr[itr]])
                score[tr[ival]]=model.decision_function(X[tr[ival]])
                score[te]+=model.decision_function(X[te])/5
            outputs[name+str(C)]=score
            print(name,C,'complete',flush=True)
        del X
    with open(BASE/'sparse.pkl','wb') as f:pickle.dump(outputs,f)
    return outputs

def metric(rows,pred):
    results={}
    for v in ['Goods','Transport','Realty','Services']:
        pairs=[(r['target'],pred.get(r['chat_id'],'NONE')) for r in rows if r['vertical']==v]
        P=sum(b!='NONE' for a,b in pairs);T=sum(a!='NONE' for a,b in pairs);C=sum(a==b and a!='NONE' for a,b in pairs)
        results[v]=(2*C/(P+T),P,T,C)
    return (sum(x[0] for x in results.values())/4,results)
def decode(meta,score,threshold,split):
    best={}
    for m,p in zip(meta,score):
        if m[0]!=split:continue
        _,ri,cid,v,s,*_=m
        # Max over candidate occurrences, retaining the original literal span.
        if cid not in best or p>best[cid][0]:
            best[cid]=(p,s,v)
    return {cid:(s if p>=threshold[v] else 'NONE') for cid,(p,s,v) in best.items()}

def fit_cat(df,meta,lins):
    y=np.array([r[5] for r in meta]); spl=np.array([r[0] for r in meta])
    for name,val in lins.items():df[name]=val
    # Contextual comparisons of scores for alternative spans.
    for name,arr in lins.items():
        tmp=pd.DataFrame({'chat':[m[2] for m in meta],'msg':[m[6] for m in meta],'start':[m[7] for m in meta],'stop':[m[8] for m in meta],'score':arr})
        for grp in [['chat'],['chat','msg'],['chat','msg','start']]:
            g=tmp.groupby(grp)['score']; key=name+'_'.join(grp)
            df[key+'max']=g.transform('max');df[key+'mean']=g.transform('mean');df[key+'diff']=arr-df[key+'max'];df[key+'rank']=g.rank(ascending=False)
    cat=list(df.select_dtypes(include=['str','object','category']).columns)
    print('cat',cat,'features',len(df.columns),flush=True)
    scores=[]
    for depth,seed in [(6,42),(8,73),(5,123)]:
        model=CatBoostClassifier(iterations=1800,depth=depth,learning_rate=.045,l2_leaf_reg=6,random_seed=seed,thread_count=8,
            eval_metric='Logloss',verbose=200,allow_writing_files=False,od_type='Iter',od_wait=200)
        model.fit(df[spl=='train'],y[spl=='train'],cat_features=cat,eval_set=(df[spl=='val'],y[spl=='val']),use_best_model=True)
        scores.append(model.predict_proba(df)[:,1]);model.save_model(str(BASE/f'cat{depth}.cbm'))
        with open(BASE/'scores.pkl','wb') as f:pickle.dump(scores,f)
        print('model',depth,'complete',flush=True)
    return scores

def report(meta,scores):
    rows=read('val')
    sc=np.mean(scores,axis=0)
    thresholds={}
    for v in ['Goods','Transport','Realty','Services']:
        vals=[]
        for t in np.arange(.10,.81,.01):
            pr=decode(meta,sc,{k:t for k in ['Goods','Transport','Realty','Services']},'val')
            _,details=metric(rows,pr); vals.append((details[v][0],float(t),details[v]))
        vals.sort(reverse=True)
        print(v,vals[:6],flush=True)
        thresholds[v]=vals[0][1]
    pred=decode(meta,sc,thresholds,'val')
    print('macro',metric(rows,pred),'thresholds',thresholds,flush=True)
    for split in ['val','test']:
        pred=decode(meta,sc,thresholds,split)
        with open(BASE/f'{split}_pred.csv','w',encoding='utf-8',newline='') as f:
            w=csv.writer(f);w.writerow(['chat_id','target_price'])
            for row in read(split):w.writerow([row['chat_id'],pred.get(row['chat_id'],'NONE')])
    return thresholds

if __name__=='__main__':
    if (BASE/'features.pkl').exists():
        with open(BASE/'features.pkl','rb') as f:df,tx,meta=pickle.load(f)
    else:df,tx,meta=prepare()
    if (BASE/'sparse.pkl').exists():
        with open(BASE/'sparse.pkl','rb') as f:lins=pickle.load(f)
    else:lins=fit_sparse(tx,meta)
    scores=fit_cat(df,meta,lins)
    report(meta,scores)
