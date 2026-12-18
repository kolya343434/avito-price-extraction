import re, csv, json, collections, pickle, math
from pathlib import Path
BASE=Path(__file__).parent
def read(name):
    rows=list(csv.DictReader(open(BASE/f'{name}.csv',encoding='utf-8')))
    for row in rows:
        row['messages']=json.loads(row.pop('payload'))
    return rows
# Digits are grouped before matching. Keep original character boundaries.
TOK=re.compile(r'\d+|[^\S\n]+|[^\d]',re.UNICODE)
def tokens(s):
    return [(('D' if m[0].isdigit() else ' ' if m[0].isspace() else m[0].lower()),m.start(),m.end()) for m in TOK.finditer(s)]
def shape(s):
    return ''.join(t[0] for t in tokens(s))
def trie_build(rows):
    patterns=set(shape(r['target']) for r in rows if r['target']!='NONE')
    patterns |= {'D','D D','D D D','D.D','D.D.D','D,D','D,D,D','D-D','D–D','D—D','D D D D','D:D','D’D','D\'D','D_D'}
    unit=['к','k','т','тр','тыс','тысяч','тысячи','тыщу','тысячу','тыс.','т.','т.р','т.р.','т р','т. р.','руб','руб.','рублей','рубля','рубль','р','р.','₽','€','$','млн','млн.','мл','м','мил','мил.','миллион','миллиона','миллионов','лям','ляма','лямов','тыщ','тыр','тыс руб','тыс. руб.','тыс.руб','тысяч рублей','млн рублей','млн руб']
    for num in ['D','D D','D D D','D.D','D.D.D','D,D']:
        for u in unit:
            for space in ['', ' ']:
                patterns.add(num+space+u)
    patterns |= set('один одну два две трехсот трёхсот три четыре пять шесть семь восемь девять десять двадцать тридцать сорок пятьдесят шестьдесят семьдесят восемьдесят девяносто сто двести триста четыреста пятьсот шестьсот семьсот восемьсот девятьсот тысяча тысячи тысяч тыщу тысячу миллион миллиона миллионов лям ляма лямов полмиллиона полтора полтинник сотку десятку'.split())
    for n in ['D','D.D','D,D','D D','D D D']:
        for u in ['м','мил','млн','млн.','мл','лям','миллион','миллиона','тыс','тысяч','т','тыщ','мр','тиш','лур','ть','тысяч руб','тыс. руб','т рублей','млн. руб.','руб/мес','руб/мес.','руб/месяц','в месяц','в сутки','+ ку','+ку','+ коммуналка','+коммуналка','+ счетчики']:
            for sep in ['', ' ']:
                patterns.add(n+sep+u)
        for n2 in ['D','D.D','D,D']:
            for sep in ['-','–','—',' + ','+']:
                patterns.add(n+sep+n2)
        for u in ['м','мил','млн','млн.','мл','лям','миллион','миллиона','т','тыс','тысяч']:
            for sep in ['', ' ']:
                for tail in ['', 'т',' т','тыс',' тыс',' тысяч',' руб',' рублей']:
                    patterns.add(n+sep+u+' D'+tail)
    words='один одну два две три четыре пять шесть семь восемь девять десять двадцать тридцать сорок пятьдесят шестьдесят семьдесят восемьдесят девяносто сто двести триста четыреста пятьсот шестьсот семьсот восемьсот девятьсот'.split()
    for w in words:
        for unitword in ['тысяча','тысячу','тысячи','тысяч','миллион','миллиона','миллионов','лям','ляма','лямов','тыс','млн']:
            patterns.add(w+' '+unitword)
            patterns.add(w+' '+unitword+' рублей')
        for w2 in words:
            if w2 in ('один','одну','два','две','три','четыре','пять','шесть','семь','восемь','девять') or w in ('один','одну','два','две','три','четыре','пять','шесть','семь','восемь','девять') or w.endswith('сот') or w in ['сто','двести','триста','четыреста']:
                patterns.add(w+' '+w2)
                for unitword in ['тысяч','тысячи','миллионов','миллиона']:
                    patterns.add(w+' '+w2+' '+unitword)
        patterns.add('миллион '+w)
    patterns |= {'1.м ..400т'.replace('1','D').replace('400','D')}
    trie={}
    for s in patterns:
        if not s.strip():continue
        node=trie
        # The placeholder is uppercase D, literals lowercase
        for c in s: node=node.setdefault(c,{})
        node['END']=True
    return trie
def spans(s,trie):
    ts=tokens(s)
    for i,(tok,start,_) in enumerate(ts):
        if tok not in trie:continue
        if tok!='D' and start and s[start-1].isalnum():continue
        node=trie
        for j in range(i,min(i+70,len(ts))):
            tok,_,end=ts[j]
            if tok not in node:break
            node=node[tok]
            if 'END' in node:
                if tok!='D' and end<len(s) and s[end].isalpha() and s[end-1].isalpha():
                    # Prefixes of words are valid only when explicitly attached to a number.
                    if not s[start:end][-1:].isalpha() or not s[start].isdigit():continue
                    if not any(ch.isdigit() for ch in s[start:end]):continue
                    if end-start>12:continue
                if s[start:end].strip()==s[start:end]:
                    yield start,end,s[start:end]
def print_coverage():
    tr=read('train')
    trie=trie_build(tr)
    for name in ['train','val']:
        rows=tr if name=='train' else read(name)
        misses=[]; c=0;n=0;total=0
        for row in rows:
            matches=[p for m in row['messages'] if not m['side'] for p in spans(m['text'],trie)]
            total+=len(matches)
            if row['target']=='NONE':continue
            n+=1
            if any(row['target']==p[-1] for p in matches):c+=1
            else: misses.append(row)
        print(name,c,n,c/n,total)
        for r in misses[:45]:
            print(repr(r['target']),[m['text'][:250] for m in r['messages'] if not m['side'] and (r['target'].strip() in m['text'] or len(m['text'])<30)][:10])
if __name__=='__main__':print_coverage()
