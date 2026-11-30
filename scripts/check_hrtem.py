"""Audit all HRTEM pairs without assuming the label foreground semantics."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
from ncempy.io import dm

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / 'Data/Raw/HRTEM'
OUT = ROOT / 'artifacts'

def main():
    metadata = pd.read_csv(ROOT / 'Data/Metadata/Dataset_metadata.csv')
    assert len(metadata) == 407 and not metadata.duplicated(['Folder','File name']).any()
    OUT.mkdir(exist_ok=True)
    records, errors, shown = [], [], set()
    for _, row in metadata.sort_values(['Material','Folder','File name']).iterrows():
        folder, name, material = row['Folder'], row['File name'], row['Material']
        ident = f'{folder}/{name}'
        try:
            x = np.asarray(dm.dmReader(str(RAW / 'images' / folder / name))['data']).squeeze()
            with Image.open(RAW / 'labels' / folder / (Path(name).stem + '_label.png')) as im:
                y = np.asarray(im)
                mode = im.mode
            if x.ndim != 2 or y.shape != x.shape or not np.isfinite(x).all() or x.min() == x.max():
                raise ValueError(f'Invalid image or mismatched dimensions: {x.shape}, {y.shape}')
            values = np.unique(y.reshape(-1, y.shape[-1]), axis=0) if y.ndim == 3 else np.unique(y)
            if mode != 'L' or not np.isin(values, [0, 255]).all() or not (y == 255).any():
                raise ValueError('Expected nonempty binary grayscale mask (0/255)')
            records.append(dict(id=ident, material=material, shape=list(x.shape), label_mode=mode, unique_count=len(values), label_values=values[:32].tolist()))
            if material not in shown:
                lo, hi = np.percentile(x, [1,99]); gray = np.uint8(np.clip((x-lo)/max(float(hi-lo),1e-12),0,1)*255)
                a = Image.fromarray(gray).convert('RGB'); a.thumbnail((512,512))
                with Image.open(RAW / 'labels' / folder / (Path(name).stem + '_label.png')) as im:
                    b = im.convert('RGB').resize(a.size, Image.Resampling.NEAREST)
                panel = Image.new('RGB',(a.width*2,a.height)); panel.paste(a,(0,0)); panel.paste(b,(a.width,0)); panel.save(OUT / f'hrtem_sample_{material}.png'); shown.add(material)
        except Exception as exc:
            errors.append(dict(id=ident,error=str(exc)))
    (OUT / 'hrtem_audit.json').write_text(json.dumps(dict(expected=len(metadata), readable=len(records), records=records, errors=errors, note='Label semantics not verified; samples show image and original label side by side.'),indent=2))
    print(f'HRTEM audit: {len(records)}/407 readable pairs; {len(errors)} errors')
    if errors: raise SystemExit('HRTEM audit failed; inspect artifacts/hrtem_audit.json')

if __name__ == '__main__': main()
