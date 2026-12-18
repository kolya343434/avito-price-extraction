import os
os.environ['TOKENIZERS_PARALLELISM']='false'
os.environ['PYTORCH_ENABLE_MPS_FALLBACK']='1'
import math, pickle, random, re, time, collections, csv
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from transformers import AutoTokenizer, AutoModel
from candidates import read
BASE=Path(__file__).parent
device=torch.device('cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu')
torch.set_num_threads(5)
random.seed(894)
torch.manual_seed(894)
print('device',device,flush=True)
tokenizer=AutoTokenizer.from_pretrained(BASE/'rubert',use_fast=True,local_files_only=True)
NUMFEAT=31
def rowfeatures(df,j,vert):
    # Maintain scaled numeric features and boundary information.
    f=df.iloc[j]
    return [
        f['raw']/7,f['scaled']/9,f['scale']/6,f['ndigits']/9,f['nletters']/15,f['nspaces']/5,
        float(f['alpha_left']),float(f['alpha_right']),float(f['space_left']),float(f['space_right']),
        float(f['digit_start']),float(f['digit_end']),float(f['longest_diff'])/10,
        *[float(vert==v) for v in ['Goods','Transport','Realty','Services']],
        np.log1p(f['gt4'])/4,np.log1p(f['lt4'])/4,np.log1p(f['gt5'])/4,np.log1p(f['lt5'])/4,
        np.log1p(f['count'])/5,np.log1p(f['count_msg'])/4,np.log1p(f['msgcount'])/5,
        f['msgfrac'],f['relpos'],f['endpos'],float(f['range_left']),float(f['range_right']),float(f['special_left']),float(f['escaped_left'])
    ]
def make_examples(df,meta):
    rows={s:read(s) for s in ['train','val','test']}
    grouped=collections.defaultdict(list)
    for j,m in enumerate(meta):
        grouped[(m[0],m[1],m[6])].append(j)
    examples=collections.defaultdict(list)
    for (split,ri,mi),idxs in grouped.items():
        row=rows[split][ri]; msgs=row['messages'];body=msgs[mi]['text']
        tok=tokenizer(body,add_special_tokens=False,return_offsets_mapping=True,truncation=False,verbose=False)
        ids=tok['input_ids'];offs=tok['offset_mapping']
        if not ids:continue
        ranges=[]
        for j in idxs:
            a,b=meta[j][7:9]
            relevant=[k for k,(x,y) in enumerate(offs) if x<b and y>a]
            if not relevant:continue
            ranges.append((j,relevant[0],relevant[-1]))
        if not ranges:continue
        # Long messages use overlapping subwindows around candidate spans.
        ranges.sort(key=lambda t:t[1])
        clusters=[]
        for rr in ranges:
            if not clusters or rr[2]-clusters[-1][0][1]>75:clusters.append([rr])
            else:clusters[-1].append(rr)
        prevs=next((m['text'] for m in reversed(msgs[:mi]) if m['side']),'')
        nexts=next((m['text'] for m in msgs[mi+1:] if m['side']),'')
        prevb=next((m['text'] for m in reversed(msgs[:mi]) if not m['side']),'')
        nextb=next((m['text'] for m in msgs[mi+1:] if not m['side']),'')
        # Multiple messages are useful when the buyer sends just a number.
        before=[];after=[]
        for m in msgs[max(0,mi-3):mi]:
            before.extend(tokenizer(('Продавец: ' if m['side'] else 'Покупатель: ')+m['text'][-240:],add_special_tokens=False,verbose=False)['input_ids'][-24:])
        for m in msgs[mi+1:mi+4]:
            after.extend(tokenizer(('Продавец: ' if m['side'] else 'Покупатель: ')+m['text'][:250],add_special_tokens=False,verbose=False)['input_ids'][:24:])
        before=before[-60:];after=after[:60]
        for cluster in clusters:
            left=max(0,min(cluster[0][1]-22,len(ids)-92))
            right=min(len(ids),max(cluster[-1][2]+18,left+92))
            if right-left>112:left=max(0,right-112)
            if cluster[0][1]<left:left=cluster[0][1]
            current=ids[left:right]
            sequence=[tokenizer.cls_token_id]+current+[tokenizer.sep_token_id]+before+[tokenizer.sep_token_id]+after+[tokenizer.sep_token_id]
            types=[0]*(len(current)+2)+[1]*(len(before)+len(after)+2)
            records=[(j,start-left+1,end-left+1,rowfeatures(df,j,row['vertical']),meta[j][5]) for j,start,end in cluster if start>=left and end<right]
            if records:examples[split].append((sequence,types,records))
    return examples

def batches(examples,batch_size,shuffle):
    order=list(range(len(examples)))
    if shuffle:random.shuffle(order)
    # Bucket by sequence length within random groups to reduce padding.
    chunks=[]
    for i in range(0,len(order),batch_size*12):
        block=sorted(order[i:i+batch_size*12],key=lambda j:len(examples[j][0]))
        chunks.extend(block[j:j+batch_size] for j in range(0,len(block),batch_size))
    if shuffle:random.shuffle(chunks)
    for inds in chunks:
        ex=[examples[i] for i in inds]
        width=max(len(x[0]) for x in ex)
        n=max(len(x[2]) for x in ex)
        tokens=np.zeros((len(ex),width),dtype=np.int64)
        types=np.zeros_like(tokens); attn=np.zeros_like(tokens)
        starts=np.zeros((len(ex),n),dtype=np.int64); ends=np.zeros_like(starts)
        feat=np.zeros((len(ex),n,NUMFEAT),dtype=np.float32)
        labels=np.zeros((len(ex),n),dtype=np.float32);mask=np.zeros_like(labels)
        indices=np.full((len(ex),n),-1,dtype=np.int64)
        for k,(seq,ty,rec) in enumerate(ex):
            tokens[k,:len(seq)]=seq; types[k,:len(seq)]=ty;attn[k,:len(seq)]=1
            for z,(j,a,b,f,y) in enumerate(rec):
                starts[k,z]=a;ends[k,z]=b;feat[k,z]=f;labels[k,z]=y;mask[k,z]=1;indices[k,z]=j
        inputs=[torch.from_numpy(a).to(device) for a in [tokens,types,attn,starts,ends,feat,labels,mask]]
        yield inputs,indices

class CandidateBert(nn.Module):
    def __init__(self):
        super().__init__()
        self.bert=AutoModel.from_pretrained(BASE/'rubert',local_files_only=True)
        for p in self.bert.embeddings.parameters():p.requires_grad=False
        h=self.bert.config.hidden_size
        self.head=nn.Sequential(nn.Linear(h*3+NUMFEAT,256),nn.GELU(),nn.Dropout(.15),nn.Linear(256,64),nn.GELU(),nn.Dropout(.1),nn.Linear(64,1))
    def forward(self,tokens,types,attn,starts,ends,features):
        hidden=self.bert(input_ids=tokens,token_type_ids=types,attention_mask=attn).last_hidden_state
        h=hidden.shape[-1]
        a=hidden.gather(1,starts.unsqueeze(-1).expand(-1,-1,h))
        b=hidden.gather(1,ends.unsqueeze(-1).expand(-1,-1,h))
        c=hidden[:,:1,:].expand(-1,starts.shape[1],-1)
        return self.head(torch.cat([a,b,c,features],dim=-1)).squeeze(-1)
def evaluate(model,ex,score):
    model.eval()
    with torch.no_grad():
        for data,ind in batches(ex,64,False):
            logits=model(*data[:6]).float().cpu().numpy()
            real=ind>=0
            score[ind[real]]=logits[real]
    return score
def score_metrics(meta,score,split):
    rows=read(split)
    best={}
    for m,p in zip(meta,score):
        if m[0]==split and (m[2] not in best or p>best[m[2]][0]):best[m[2]]=(p,m[4])
    result={}
    for v in ['Goods','Transport','Realty','Services']:
        pairs=[(r['target'],best.get(r['chat_id'],(-100,'NONE'))) for r in rows if r['vertical']==v]
        vals=[]
        for t in np.arange(-3,1,.25):
            P=sum(b[0]>=t for a,b in pairs);T=sum(a!='NONE' for a,b in pairs);C=sum(a==b[1] and a!='NONE' and b[0]>=t for a,b in pairs)
            vals.append(2*C/(P+T))
        result[v]=max(vals)
    return sum(result.values())/4,result

def main():
    if (BASE/'neural2_examples.pkl').exists():
        with open(BASE/'neural2_examples.pkl','rb') as f:examples,meta=pickle.load(f)
    else:
        with open(BASE/'features.pkl','rb') as f:df,tx,meta=pickle.load(f)
        examples=make_examples(df,meta)
        with open(BASE/'neural2_examples.pkl','wb') as f:pickle.dump((examples,meta),f)
        del df,tx
    print({k:len(v) for k,v in examples.items()},flush=True)
    model=CandidateBert().to(device)
    opt=torch.optim.AdamW([{'params':[p for p in model.bert.parameters() if p.requires_grad],'lr':6e-5},{'params':model.head.parameters(),'lr':4e-4}],weight_decay=.01)
    scores=[]
    for epoch in range(6):
        model.train()
        start=time.time();total=0
        for step,(data,ind) in enumerate(batches(examples['train'],64,True)):
            opt.zero_grad(set_to_none=True)
            logits=model(*data[:6])
            labels,mask=data[6:]
            weight=1+0.2*data[5][:,:,13]+0.4*data[5][:,:,15]+1.0*data[5][:,:,16]
            loss=(F.binary_cross_entropy_with_logits(logits,labels,reduction='none',pos_weight=torch.tensor(1.3,device=device))*mask*weight).sum()/(mask*weight).sum()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            opt.step()
            total+=loss.item()
            if step%60==0:print(epoch,step,round(total/(step+1),4),'seconds',round(time.time()-start,1),flush=True)
        sc=np.full(len(meta),-100.,dtype=np.float32)
        evaluate(model,examples['val'],sc);evaluate(model,examples['test'],sc)
        scores.append(sc)
        with open(BASE/'neural2_scores.pkl','wb') as f:pickle.dump(scores,f)
        print('epoch',epoch,'seconds',round(time.time()-start,1),'val',score_metrics(meta,sc,'val'),flush=True)
        # Reduce learning rate after each pass.
        for group in opt.param_groups:group['lr']*=.75
if __name__=='__main__':main()
