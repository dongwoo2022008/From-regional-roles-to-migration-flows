"""Revision analyses for the SD first-round review (2026-08/09).
R4  (Reviewer 1, comment 2): structure-constrained permutation benchmarks
R5  (Reviewer 1, comment 3): influence of large municipalities (exclusion, LOO, contribution shares)
FL4 (Reviewer 2, comment 3): four-level aggregation robustness
All use the pooled 2006-2025 network, static roles, SEED=20260716, B=1000."""
import json, csv, numpy as np
DATA='/home/claude/paper4_work/data'; OUT='/home/claude/paper4_work/outputs'
SEED=20260716; B=1000
ROLES=['SUP','ANC','OUT','ESC','LAND','HTR']; RIDX={r:i for i,r in enumerate(ROLES)}
ENGROLE={'Supplier-return':'SUP','Low-mobility anchor':'ANC','Gradual outflow':'OUT',
         'Escalator':'ESC','Landing zone':'LAND','High-turnover reception':'HTR'}
# pre-specified sign matrix (13 confirmatory unordered pairs)
M={'SUP':{'ANC':'-','OUT':'-','ESC':'+','LAND':'+','HTR':'+'},
   'ANC':{'SUP':'+','ESC':'+','LAND':'+','HTR':'+'},
   'OUT':{'SUP':'+','ESC':'+','LAND':'+','HTR':'+'},
   'ESC':{'SUP':'-','ANC':'-','OUT':'-','LAND':'+','HTR':'+'},
   'LAND':{'SUP':'-','ANC':'-','OUT':'-','ESC':'-'},
   'HTR':{'SUP':'-','ANC':'-','OUT':'-','ESC':'-'}}
PAIRS=[]
for a in range(6):
    for b in range(a+1,6):
        p=M[ROLES[a]].get(ROLES[b])
        if p: PAIRS.append((a,b,p))
assert len(PAIRS)==13

Z=np.load(f'{OUT}/muni_matrices.npz'); A=Z['A_age'].sum(axis=0); panel=list(Z['panel'])
static={}; 
for r in csv.DictReader(open(f'{DATA}/role_assignment_229.csv',encoding='utf-8-sig')):
    static[int(r['panel_code'])]=ENGROLE[r['role']]
labels=np.array([RIDX[static[c]] for c in panel])
N=len(panel)

def F_from(labels_vec, Amat=A):
    R=np.zeros((Amat.shape[0],6))
    R[np.arange(Amat.shape[0]),labels_vec]=1
    return R.T@Amat@R
def signmatch(F):
    n=0; det=[]
    for a,b,p in PAIRS:
        fij,fji=F[a,b],F[b,a]; T=fij+fji
        E=100*(fij-fji)/T if T>0 else 0.0
        ok=(E>0)==(p=='+') if E!=0 else False
        n+=ok; det.append((f'{ROLES[a]}→{ROLES[b]}',p,round(float(E),2),bool(ok)))
    return n,det

F0=F_from(labels); n0,det0=signmatch(F0)
print(f'baseline sign match (reproduction check): {n0}/13'); assert n0==11
res={'baseline':{'signmatch':n0}}

# ---------- R4: constrained permutations (R1-2) ----------
gross=A.sum(axis=0)+A.sum(axis=1)
ter=np.digitize(gross, np.quantile(gross,[1/3,2/3]))            # volume terciles 0/1/2
sido=np.array([c//1000 for c in panel])
metro=np.isin(sido,[11,26,27,28,29,30,31,36]).astype(int)        # metropolitan-status
capital=np.isin(sido,[11,28,41]).astype(int)                     # capital region
def perm_test(strata, name):
    rng=np.random.default_rng(SEED)
    null=np.empty(B,dtype=int)
    for b in range(B):
        lp=labels.copy()
        for s in np.unique(strata):
            idx=np.where(strata==s)[0]
            lp[idx]=lp[rng.permutation(idx)]
        null[b]=signmatch(F_from(lp))[0]
    p=float((null>=n0).mean())
    out={'scheme':name,'strata_sizes':[int((strata==s).sum()) for s in np.unique(strata)],
         'null_mean':round(float(null.mean()),2),
         'null_95':[int(np.percentile(null,2.5)),int(np.percentile(null,97.5))],'p_one_sided':round(p,4)}
    print(f"R4 {name}: null mean {out['null_mean']}, 95% {out['null_95']}, p={p:.4f}")
    return out
res['R4_constrained_permutation']={
 'volume_terciles':perm_test(ter,'within volume terciles'),
 'metro_status':perm_test(metro,'within metropolitan status'),
 'capital_region':perm_test(capital,'within capital region / rest')}

# ---------- R5: hub influence (R1-3) ----------
order=np.argsort(-gross)
res['R5_influence']={}
excl={}
for K in (5,10,25):
    keep=np.ones(N,bool); keep[order[:K]]=False
    Ak=A[np.ix_(keep,keep)]
    nk,detk=signmatch(F_from(labels[keep],Ak))
    excl[f'top{K}_excluded']={'signmatch':int(nk),
        'excluded_codes':[int(panel[i]) for i in order[:K]],
        'flipped':[d[0] for d,d0 in zip(detk,det0) if d[3]!=d0[3]]}
    print(f"R5a top-{K} excluded: {nk}/13, flipped: {excl[f'top{K}_excluded']['flipped']}")
res['R5_influence']['exclusion']=excl
# LOO via contribution subtraction
Rind=np.zeros((N,6)); Rind[np.arange(N),labels]=1
Odest=A@Rind    # [i, role_j] outflow of i to role j
Iorig=A.T@Rind  # [i, role_s] inflow to i from role s
loo=np.empty(N,dtype=int)
for i in range(N):
    Fi=F0.copy(); ri=labels[i]
    Fi[ri,:]-=Odest[i]; Fi[:,ri]-=Iorig[i]
    loo[i]=signmatch(Fi)[0]
res['R5_influence']['leave_one_out']={'min':int(loo.min()),'max':int(loo.max()),
    'n_below_11':int((loo<11).sum()),'n_at_11':int((loo==11).sum()),'n_above_11':int((loo>11).sum()),
    'munis_changing_count':[int(panel[i]) for i in np.where(loo!=n0)[0]],
    'loo_values_changing':[int(v) for v in loo[loo!=n0]]}
print(f"R5b LOO: min {loo.min()}, max {loo.max()}, <11: {(loo<11).sum()}, ≠11: {(loo!=11).sum()}")
# channel contribution concentration
conc=[]
for a,b,p in PAIRS:
    ia=np.where(labels==a)[0]; ib=np.where(labels==b)[0]
    sub=A[np.ix_(ia,ib)]; sub2=A[np.ix_(ib,ia)]
    grossch=sub.sum()+sub2.sum()
    contrib={}
    for k,i in enumerate(ia): contrib[int(panel[i])]=contrib.get(int(panel[i]),0)+int(sub[k,:].sum()+sub2[:,k].sum())
    for k,i in enumerate(ib): contrib[int(panel[i])]=contrib.get(int(panel[i]),0)+int(sub2[k,:].sum()+sub[:,k].sum())
    v=sorted(contrib.values(),reverse=True); tot2=2*grossch  # each move counted at both ends
    conc.append({'pair':f'{ROLES[a]}→{ROLES[b]}','gross':int(grossch),
                 'top1_share':round(v[0]/tot2,3),'top5_share':round(sum(v[:5])/tot2,3)})
res['R5_influence']['channel_concentration']=conc
print('R5c top1 share range:',min(c['top1_share'] for c in conc),'-',max(c['top1_share'] for c in conc))

# ---------- FL4: four-level aggregation (R2-3) ----------
LVL={'ANC':0,'OUT':0,'SUP':1,'ESC':2,'LAND':3,'HTR':3}
lab4=np.array([LVL[ROLES[l]] for l in labels])
def F4_from(l4vec):
    R=np.zeros((N,4)); R[np.arange(N),l4vec]=1
    return R.T@A@R
F4=F4_from(lab4)
P4=[(a,b) for a in range(4) for b in range(a+1,4)]  # all 6 pairs predicted +: lower->higher
def sm4(F4m):
    n=0; det=[]
    for a,b in P4:
        T=F4m[a,b]+F4m[b,a]; E=100*(F4m[a,b]-F4m[b,a])/T if T>0 else 0
        ok=E>0; n+=ok; det.append((f'L{a+1}→L{b+1}',round(float(E),2),bool(ok)))
    return n,det
n4,det4=sm4(F4)
rng=np.random.default_rng(SEED)
null4=np.empty(B,dtype=int)
for b in range(B):
    null4[b]=sm4(F4_from(lab4[rng.permutation(N)]))[0]
p4=float((null4>=n4).mean())
res['FL4_four_level']={'signmatch':f'{n4}/6','detail':det4,'null_mean':round(float(null4.mean()),2),
    'null_95':[int(np.percentile(null4,2.5)),int(np.percentile(null4,97.5))],'p_one_sided':round(p4,4)}
print(f'FL4: {n4}/6 signs, E:',[d[1] for d in det4],f'null {null4.mean():.2f}, p={p4:.4f}')

json.dump(res,open(f'{OUT}/revision_analyses_result.json','w'),indent=2,default=int)
print('saved revision_analyses_result.json')
