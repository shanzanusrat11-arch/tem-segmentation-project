import json
from pathlib import Path
import numpy as np
from PIL import Image
exp=Path(__file__).resolve().parents[1]
a=exp/'evaluation/full'
d=exp.parent/'dinov2_segmentation/evaluation/full'
rows={r['image_id']:r for r in json.loads((d/'image_results.json').read_text())}
def load(p):
    with Image.open(p) as im: return np.array(im)
count=0
for folder in sorted((d/'examples').iterdir()):
    if not folder.is_dir(): continue
    other=a/'examples'/folder.name
    record=json.loads((folder/'record.json').read_text())
    r=rows[record['image_id']]
    assert np.array_equal(load(folder/'image.png'),load(other/'image.png')), folder
    gt=load(folder/'ground_truth.png')
    assert np.array_equal(gt,load(other/'ground_truth.png')), folder
    pred=load(folder/'D.png')
    assert gt.shape==pred.shape==(r['height'],r['width'])
    assert set(np.unique(gt)) <= {0,1,255} and set(np.unique(pred)) <= {0,1,255}
    g=gt>0; p=pred>0
    for k,v in [('tp',p&g),('fp',p&~g),('fn',~p&g),('tn',~p&~g)]:
        assert int(np.count_nonzero(v))==r[k], (folder,k)
    count+=1
    print(folder.name, 'PASS')
assert count==9
print('ALL NINE DINOV2 MASKS VERIFIED')
