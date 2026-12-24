import csv
from pathlib import Path
from collections import Counter

root = Path(__file__).resolve().parents[1]
folder = root / 'manual_review'
def read(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))

manual = read(folder/'manual.csv')
key = read(folder/'key.csv')
ids = {str(i) for i in range(1,61)}
for rows in [manual,key]:
    assert len(rows)==60 and {r['id'] for r in rows}==ids
patches = {r['id']:r['patch_id'] for r in key}
assert len(set(patches.values()))==60
auto = {}
for r in read(root/'annotation/labels.csv'):
    assert auto.setdefault(r['patch_id'], r)==r
types = ['smooth','alias','texture','halo','other']
pairs = []
for r in manual:
    a = auto[patches[r['id']]]
    human = set(r['types'].split(';'))
    assert human=={'none'} or human<=set(types)
    if human=={'none'}:
        human.clear()
    machine = set(a['types'].split(';'))-{''}
    assert machine<=set(types) and bool(machine)==bool(int(a['artifact_present']))
    pairs.append((human,machine,dict(id=r['id'],patch_id=a['patch_id'],dataset=a['set'],image=a['image'],model=a['model'],manual_types=r['types'],auto_types=a['types'] or 'none',exact=int(human==machine),presence_match=int(bool(human)==bool(machine)))))
assert len({(r['dataset'],r['image']) for h,m,r in pairs})==60
def save(name,rows):
    with (folder/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
save('comparison.csv',[r for h,m,r in pairs])
stats=[]
for t in ['any']+types:
    c=Counter((bool(h),bool(m)) if t=='any' else (t in h,t in m) for h,m,r in pairs)
    stats.append(dict(label=t,both=c[1,1],manual_only=c[1,0],auto_only=c[0,1],neither=c[0,0]))
save('agreement.csv',stats)
for k in ['dataset','model','exact','manual_types']:
    print(k,Counter(r[k] for h,m,r in pairs))
