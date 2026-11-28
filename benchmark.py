import json,time,tracemalloc,statistics
import numpy as np
from engine import SearchEngine,demo_docs

def run():
 e=SearchEngine(':memory:');e.ingest(demo_docs(1000));queries=[(f'identifier{i} troubleshooting',f'doc-{i}') for i in range(0,1000,10)];out={}
 for mode in ['bm25','vector','hybrid','hybrid_cached']:
  actual=mode.split('_')[0];cached=mode.endswith('cached')
  if cached:
   for q,_ in queries:e.search(q,5,actual)
  ts=[];hits=[];rr=[];tracemalloc.start()
  for q,target in queries:
   t=time.perf_counter();r=e.search(q,5,actual,cached);ts.append((time.perf_counter()-t)*1000)
   rank=next((i for i,h in enumerate(r,1) if h['source']==target),0);hits.append(bool(rank));rr.append(1/rank if rank else 0)
  _,peak=tracemalloc.get_traced_memory();tracemalloc.stop();out[mode]={'recall_at_5':statistics.mean(hits),'mrr_at_5':statistics.mean(rr),'p50_ms':float(np.percentile(ts,50)),'p95_ms':float(np.percentile(ts,95)),'python_peak_kib':peak/1024}
 out['scope']='1000 synthetic chunks, 100 exact-identifier queries; warm cache benchmark; Python allocations only, excludes native arrays and index construction';out['vector_matrix_bytes']=e.matrix.nbytes;e.close();return out
if __name__=='__main__':print(json.dumps(run(),indent=2))
