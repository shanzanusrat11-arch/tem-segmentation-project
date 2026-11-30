"""Build and validate microscopy metadata before atomically publishing SQLite."""
import argparse
import sqlite3
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

import h5py
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / 'Data/Raw'
DB = ROOT / 'Data/Database/microscopy.db'
SCHEMA = '''CREATE TABLE images (
    image_id TEXT PRIMARY KEY, source_dataset TEXT NOT NULL,
    original_filename TEXT, image_path TEXT, label_path TEXT,
    width_px INTEGER, height_px INTEGER, image_format TEXT,
    label_format TEXT, label_type TEXT, material TEXT,
    nominal_particle_size_nm REAL, particle_shape TEXT,
    support_material TEXT, instrument TEXT, dosage_e_per_a2 REAL,
    pixel_size_nm REAL, pixel_size_source TEXT, source_folder TEXT, split TEXT
)'''
INSERT = 'INSERT INTO images VALUES (' + ','.join(['?'] * 20) + ')'


def relative(path):
    return path.relative_to(ROOT).as_posix()


def require_file(path):
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def nullable(value):
    return None if pd.isna(value) else value


def safe_float(value):
    try:
        return None if pd.isna(value) else float(value)
    except (TypeError, ValueError):
        return None


def dimensions(path):
    with Image.open(require_file(path)) as image:
        return image.size


def load_emps(con):
    folder = RAW / 'EMPs'
    def ids(name):
        return {Path(str(v).strip()).stem for v in
                pd.read_csv(folder / name, header=None).iloc[:, 0]}
    train, test = ids('train.csv'), ids('test.csv')
    if train & test:
        raise ValueError('EMPS supplied splits overlap')
    for _, row in pd.read_csv(folder / 'metadata.csv').iterrows():
        name = str(row['filename']).strip()
        stem = Path(name).stem
        image, label = folder / 'images' / name, folder / 'segmaps' / name
        if stem not in train | test:
            raise ValueError(f'Missing EMPS split: {name}')
        width, height = dimensions(image)
        if dimensions(label) != (width, height):
            raise ValueError(f'EMPS dimension mismatch: {name}')
        con.execute(INSERT, (
            f'EMPS:{stem}', 'EMPS', name, relative(image), relative(label),
            width, height, image.suffix.lower().lstrip('.'),
            label.suffix.lower().lstrip('.'), 'instance',
            None, None, None, None, None, None, None,
            'scale_bar_in_image', relative(folder),
            'train' if stem in train else 'test'))


def load_hrtem(con):
    base = RAW / 'HRTEM'
    metadata = pd.read_csv(ROOT / 'Data/Metadata/Dataset_metadata.csv')
    metadata = metadata.sort_values(['Material', 'Folder', 'File name'])
    if len(metadata) != 407 or metadata.duplicated(['Folder', 'File name']).any():
        raise ValueError('Expected 407 unique HRTEM metadata records')
    for _, row in metadata.iterrows():
        name, folder, material = (str(row[k]).strip() for k in
                                  ['File name', 'Folder', 'Material'])
        image = require_file(base / 'images' / folder / name)
        label = base / 'labels' / folder / (Path(name).stem + '_label.png')
        width, height = dimensions(label)
        con.execute(INSERT, (
            f'HRTEM:{folder}/{name}', 'HRTEM', name, relative(image),
            relative(label), width, height, 'dm3', 'png', 'binary', material,
            safe_float(row.get('Nanoparticle Size (nm)')),
            nullable(row.get('Nanoparticle Shape')), nullable(row.get('Support')),
            nullable(row.get('Instrument')), safe_float(row.get('Dosage (e/A2)')),
            safe_float(row.get('Pixel Scale (nm)')), 'Dataset_metadata.csv',
            folder, 'unassigned'))


def load_co3o4(con):
    folder = RAW / 'Co3O4'
    image = folder / 'training_images.h5'
    label = folder / 'training_labels.h5'
    with h5py.File(image, 'r') as a, h5py.File(label, 'r') as b:
        images, labels = a['images'], b['labels']
        if len(images) != len(labels):
            raise ValueError('Co3O4 image/label counts differ')
        for i in range(len(images)):
            shape, target = images[i].shape, labels[i].shape
            if len(shape) != 2 or target[:2] != shape:
                raise ValueError(f'Co3O4 dimension mismatch: {i}')
            height, width = map(int, shape)
            con.execute(INSERT, (
                f'Co3O4:{i:03d}', 'Co3O4', f'sample_{i:03d}',
                relative(image) + f'::images[{i}]',
                relative(label) + f'::labels[{i}]', width, height,
                'hdf5', 'hdf5', 'one_hot_binary', 'Co3O4',
                None, None, None, None, None, None,
                'dataset_description_67_to_86_pm', relative(folder), None))


def validate(con):
    counts = dict(con.execute('SELECT source_dataset, COUNT(*) FROM images GROUP BY source_dataset'))
    materials = dict(con.execute("SELECT material, COUNT(*) FROM images WHERE source_dataset='HRTEM' GROUP BY material"))
    if counts != {'EMPS': 465, 'HRTEM': 407, 'Co3O4': 256}:
        raise ValueError(f'Unexpected dataset counts: {counts}')
    if materials != {'Au': 356, 'Ag': 40, 'CdSe': 11}:
        raise ValueError(f'Unexpected HRTEM materials: {materials}')
    if con.execute('PRAGMA integrity_check').fetchall() != [('ok',)]:
        raise ValueError('SQLite integrity check failed')
    if con.execute('SELECT COUNT(*) FROM images WHERE image_id IS NULL OR image_id = \'\' OR width_px <= 0 OR height_px <= 0 OR width_px IS NULL OR height_px IS NULL').fetchone()[0]:
        raise ValueError('Invalid identifiers or dimensions')
    print('Dataset counts:', counts, 'Total:', sum(counts.values()))
    print('HRTEM materials:', materials)
    print('EMPS splits:', dict(con.execute("SELECT split, COUNT(*) FROM images WHERE source_dataset='EMPS' GROUP BY split")))


def build(destination):
    destination = destination.resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    # Run with no concurrent database writers/readers during publication.
    with TemporaryDirectory(prefix='.microscopy-', dir=destination.parent) as work:
        temporary = Path(work) / 'candidate.db'
        with closing(sqlite3.connect(temporary)) as con:
            with con:
                con.execute(SCHEMA)
                load_emps(con)
                load_hrtem(con)
                load_co3o4(con)
                validate(con)
        with closing(sqlite3.connect(temporary.as_uri() + '?mode=ro', uri=True)) as con:
            validate(con)
        for suffix in ('-wal', '-shm', '-journal'):
            if Path(str(destination) + suffix).exists():
                raise RuntimeError(f'Active or stale SQLite sidecar: {destination}{suffix}')
        temporary.replace(destination)
    print('DATABASE ETL SUCCESSFUL:', destination)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=DB)
    build(parser.parse_args().output)
