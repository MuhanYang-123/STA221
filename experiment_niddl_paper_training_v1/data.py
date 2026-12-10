"""Fixed independent full-frame pairs from existing whole-video splits."""
import csv,hashlib,json
from pathlib import Path
import numpy as np
import tifffile

ROOT=Path(__file__).resolve().parent


def hash_file(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()
def stable_hash(value):return hashlib.sha256(json.dumps(value,sort_keys=True).encode()).hexdigest()
def fingerprint(path):
    p=Path(path);s=p.stat();return dict(path=str(p.resolve()),bytes=s.st_size,mtime_ns=s.st_mtime_ns)
def atomic_json(path,value):
    temp=path.with_name(path.name+'.partial');temp.write_text(json.dumps(value,indent=2,allow_nan=False));temp.replace(path)
def write_csv(path,rows):
    temp=path.with_name(path.name+'.partial')
    with temp.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    temp.replace(path)


def prepare():
    original=ROOT.parent/'experiment_fixed_split_v1/training/data_manifest.json'
    source=json.loads(original.read_text());expected=source['manifest_hash']
    if stable_hash({k:v for k,v in source.items() if k!='manifest_hash'})!=expected:raise ValueError('Original data manifest changed')
    records=source['videos'];spec=json.loads((ROOT/'paper_training_spec.json').read_text())
    if len(records)!=300 or {r['video'] for r in records}!=set(range(1,301)):raise ValueError('Expected original 300-video split')
    selected={};sources={}
    for row in records:
        n=row['video'];split='train' if n<=100 else 'validation' if n<=200 else 'test'
        if row['split']!=split or row['shape'][1:]!=[250,250]:raise ValueError('Unexpected split or image size')
        for kind in ['original','noisy']:
            if fingerprint(row[kind]['path'])!=row[kind]:raise ValueError('Paired source changed')
        sources[str(n)]={k:row[k] for k in ['video','group','split','shape','original','noisy']}
        count=10 if split=='train' else 6
        rng=np.random.default_rng(np.random.SeedSequence([spec['seed'],n,{'train':1,'validation':2,'test':3}[split]]))
        # One frame from each temporal stratum. No neighboring frames become channels.
        boundaries=np.linspace(0,row['shape'][0],count+1,dtype=int)
        indices=[int(rng.integers(boundaries[i],boundaries[i+1])) for i in range(count)]
        selected.setdefault(split,[]).extend([dict(video=n,group=row['group'],frame_0based=i) for i in indices])
    if [len(selected[s]) for s in ['train','validation','test']]!=[1000,600,600]:raise ValueError('Pair counts differ from protocol')
    result=dict(parent_manifest=str(original),parent_manifest_sha256=hash_file(original),original_manifest_hash=expected,
                sources=sources,pairs=selected,geometry=[250,250],normalization=spec['normalization'],
                data_adaptation='1000 individual full-frame pairs from training IDs 1..100; separate 600-frame validation and test pools; no external 80-video data',
                sampling_seed=spec['seed'])
    path=ROOT/'data_manifest.json'
    if path.exists() and json.loads(path.read_text())!=result:raise ValueError('Preserve differing new data selection')
    atomic_json(path,result)
    print('Data verified: 1000 full-frame train pairs; 600 validation; 600 reserved test; native 250x250',flush=True)
    return result


def load_pairs(manifest,split):
    rows=manifest['pairs'][split];shape=tuple(manifest['geometry'])
    x=np.empty((len(rows),1,*shape),dtype=np.uint16);y=np.empty_like(x)
    by_video={}
    for index,row in enumerate(rows):by_video.setdefault(row['video'],[]).append((index,row['frame_0based']))
    for counter,(number,indices) in enumerate(sorted(by_video.items()),1):
        source=manifest['sources'][str(number)]
        for kind in ['noisy','original']:
            if fingerprint(source[kind]['path'])!=source[kind]:raise ValueError('Selected source changed')
        with tifffile.TiffFile(source['noisy']['path']) as noisy,tifffile.TiffFile(source['original']['path']) as clean:
            for index,frame in indices:
                a=noisy.pages[frame].asarray();b=clean.pages[frame].asarray()
                if a.shape!=shape or b.shape!=shape or a.dtype!=np.uint16 or b.dtype!=np.uint16:raise ValueError('Bad paired frame')
                x[index,0]=a;y[index,0]=b
        if counter==1 or counter%25==0:print('Loaded %s frames from %d/%d videos'%(split,counter,len(by_video)),flush=True)
    return x,y
