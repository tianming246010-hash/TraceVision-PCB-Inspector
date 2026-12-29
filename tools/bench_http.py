from tools.field_test import match,labels,DATA
import numpy as np
from http.client import HTTPConnection
import json,time,statistics
from concurrent.futures import ThreadPoolExecutor

def post(paths):
    blobs=[p.read_bytes() for p in paths]
    multi=len(paths)>1
    raw=b''.join(len(b).to_bytes(4,'big')+b for b in blobs) if multi else blobs[0]
    conn=HTTPConnection('127.0.0.1',7877,timeout=60)
    try:
        conn.request('POST','/api/detect_batch' if multi else '/api/detect_raw',raw)
        res=conn.getresponse()
        data=json.loads(res.read())
        if res.status!=200:
            raise ValueError(data)
        return data if multi else [data]
    finally:
        conn.close()

def score(path,row):
    cls,xy=labels(DATA/'test/labels'/(path.stem+'.txt'))
    truth=cls,xy*np.array([row['width'],row['height']]*2)
    boxes=row['boxes']
    coords=np.array([[r[k] for k in ('x1','y1','x2','y2')] for r in boxes]).reshape(-1,4)
    scores=np.array([r['score'] for r in boxes])
    ids=np.array([r['cls'] for r in boxes])
    return match(truth,(coords,scores,ids),.25)

if __name__=='__main__':
    paths=sorted((DATA/'test/images').glob('*.jpg'))
    for size,workers in [(1,1),(4,2)]:
        start=time.perf_counter()
        with ThreadPoolExecutor(workers) as pool:
            rows=[row for batch in pool.map(post,[paths[i:i+size] for i in range(0,len(paths),size)]) for row in batch]
        print(size,len(paths)/(time.perf_counter()-start),np.sum([score(p,r) for p,r in zip(paths,rows)],axis=0))
        for k in ('elapsed_ms','decode_ms'):
            print(k,statistics.mean(r[k] for r in rows))
        print({k:statistics.mean(r['stages_ms'][k] for r in rows) for k in rows[0]['stages_ms']})
