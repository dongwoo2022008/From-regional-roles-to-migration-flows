"""Revision analyses, step 0: municipality-level pooled OD matrices.
Builds A_age[8,229,229] (pooled over 2006-2025, self-loops excluded, harmonised)
and A_pooled[229,229]. Same conventions as build_role_flow_tensor.py."""
import json, csv, numpy as np
RAW='/mnt/user-data/uploads/migration_cache/_shared/raw'
DATA='/home/claude/paper4_work/data'; OUT='/home/claude/paper4_work/outputs'
AGES=["10세이하","10대","20대","30대","40대","50대","60대","70대이상"]  # raw-file keys
YEARS=list(range(2006,2026))
hm={}; DROP=set()
for r in csv.DictReader(open(f'{DATA}/sgg_harmonize_map.csv',encoding='utf-8-sig')):
    raw=int(r['raw_code']); pc=r['panel_code'].strip()
    if pc=='': DROP.add(raw)
    else: hm[raw]=int(pc)
ENGROLE={'Supplier-return':'SUP','Low-mobility anchor':'ANC','Gradual outflow':'OUT',
         'Escalator':'ESC','Landing zone':'LAND','High-turnover reception':'HTR'}
static={}
for r in csv.DictReader(open(f'{DATA}/role_assignment_229.csv',encoding='utf-8-sig')):
    static[int(r['panel_code'])]=ENGROLE[r['role']]
panel=sorted(static); PIDX={c:i for i,c in enumerate(panel)}
def harm(c):
    if c in DROP: return None
    return hm.get(c,c)
A=np.zeros((8,len(panel),len(panel)),dtype=np.int64)
tot=0
for y in YEARS:
    for ai,a in enumerate(AGES):
        d=json.load(open(f'{RAW}/flow-all__sgg__{y}__{a}__ALL.json',encoding='utf-8'))['data']
        for x in d:
            o=harm(x['ori']); dd=harm(x['des'])
            if o is None or dd is None or o==dd: continue
            A[ai,PIDX[o],PIDX[dd]]+=x['flow']; tot+=x['flow']
assert tot==A.sum()
print(f'A built: total={A.sum():,} (expect 93,950,706)')
assert A.sum()==93_950_706, 'total mismatch'
np.savez_compressed(f'{OUT}/muni_matrices.npz', A_age=A, panel=np.array(panel))
print('saved muni_matrices.npz')
