"""Local hybrid search, persisted chunks and extractive grounded answers."""
import hashlib, json, math, re, sqlite3
from collections import Counter, OrderedDict, defaultdict
from pathlib import Path
import numpy as np

def tokens(text): return re.findall(r"\b\w+\b", text.lower())

class HashEncoder:
    """Deterministic lexical vectors; not a neural semantic embedding."""
    def __init__(self, dimensions=512): self.dimensions=dimensions
    def encode(self, texts):
        x=np.zeros((len(texts),self.dimensions),dtype=np.float32)
        for i,text in enumerate(texts):
            for term,n in Counter(tokens(text)).items():
                h=int.from_bytes(hashlib.blake2b(term.encode(),digest_size=8).digest(),'little')
                x[i,h%self.dimensions]+=math.log1p(n)
        return x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-12)

class NeuralEncoder:
    def __init__(self, model='sentence-transformers/all-MiniLM-L6-v2'):
        from sentence_transformers import SentenceTransformer
        self.model=SentenceTransformer(model)
    def encode(self,texts): return np.asarray(self.model.encode(texts,normalize_embeddings=True),dtype=np.float32)

class SearchEngine:
    def __init__(self, path='index.sqlite', encoder=None, cache_size=128):
        self.db=sqlite3.connect(path)
        self.db.execute('CREATE TABLE IF NOT EXISTS chunks(id TEXT PRIMARY KEY, source TEXT, text TEXT)')
        self.encoder=encoder or HashEncoder(); self.cache=OrderedDict(); self.cache_size=cache_size
        self.rebuild()
    def close(self): self.db.close()
    def upsert(self,source,text,chunk_words=100,overlap=20):
        if not source or chunk_words<=overlap or overlap<0: raise ValueError('invalid source or chunk size')
        words=text.split(); chunks=[]
        for start in range(0,len(words),chunk_words-overlap):
            piece=' '.join(words[start:start+chunk_words]); chunks.append((f'{source}#{start}',source,piece))
            if start+chunk_words>=len(words): break
        with self.db:
            self.db.execute('DELETE FROM chunks WHERE source=?',(source,))
            self.db.executemany('INSERT INTO chunks VALUES(?,?,?)',chunks)
        self.rebuild()
    def ingest(self,documents,chunk_words=100,overlap=20):
        if chunk_words<=overlap or overlap<0: raise ValueError('invalid chunk size')
        with self.db:
            for source,text in documents.items():
                if not source: raise ValueError('empty source')
                self.db.execute('DELETE FROM chunks WHERE source=?',(source,))
                words=text.split()
                for start in range(0,len(words),chunk_words-overlap):
                    self.db.execute('INSERT INTO chunks VALUES(?,?,?)',(f'{source}#{start}',source,' '.join(words[start:start+chunk_words])))
                    if start+chunk_words>=len(words): break
        self.rebuild()
    def rebuild(self):
        self.rows=self.db.execute('SELECT id,source,text FROM chunks ORDER BY id').fetchall()
        self.postings=defaultdict(dict); self.lengths=[]
        for i,(_,_,txt) in enumerate(self.rows):
            ts=tokens(txt); self.lengths.append(len(ts))
            for t,n in Counter(ts).items(): self.postings[t][i]=n
        self.avg=sum(self.lengths)/max(len(self.rows),1) or 1
        self.matrix=self.encoder.encode([r[2] for r in self.rows]) if self.rows else None
        self.cache.clear()
    def lexical(self,q):
        scores=defaultdict(float); N=len(self.rows)
        for t in set(tokens(q)):
            posting=self.postings.get(t,{})
            idf=math.log1p((N-len(posting)+.5)/(len(posting)+.5))
            for i,tf in posting.items():
                scores[i]+=idf*tf*2.2/(tf+1.2*(.25+.75*self.lengths[i]/self.avg))
        return sorted(scores,key=lambda i:(-scores[i],i))
    def vector(self,q):
        if self.matrix is None:return []
        s=self.matrix@self.encoder.encode([q])[0]
        return [int(i) for i in np.argsort(-s,kind='stable') if s[i]>0]
    def search(self,q,k=5,mode='hybrid',cached=True):
        if k<1 or mode not in ('hybrid','bm25','vector'):raise ValueError('invalid k or mode')
        key=(q,k,mode)
        if cached and key in self.cache:
            self.cache.move_to_end(key);return [dict(x) for x in self.cache[key]]
        lex=self.lexical(q) if mode!='vector' else []; vec=self.vector(q) if mode!='bm25' else []
        score=defaultdict(float)
        for ranks in (lex[:max(k,50)],vec[:max(k,50)]):
            for rank,i in enumerate(ranks,1):score[i]+=1/(60+rank)
        ids=sorted(score,key=lambda i:(-score[i],i))[:k]
        hits=[dict(id=self.rows[i][0],source=self.rows[i][1],text=self.rows[i][2],score=score[i]) for i in ids]
        if cached and self.cache_size>0:
            self.cache[key]=hits;self.cache.move_to_end(key)
            if len(self.cache)>self.cache_size:self.cache.popitem(last=False)
        return [dict(x) for x in hits]
    def answer(self,q,k=3):
        hits=self.search(q,k)
        if not hits:return {'answer':'No matching evidence found.','sources':[]}
        return {'answer':'\n'.join(f'[{i+1}] {h["text"]}' for i,h in enumerate(hits)), 'sources':[h['id'] for h in hits]}

def demo_docs(n=500):
    return {f'doc-{i}':f'Product ticket identifier{i} category{i%13} troubleshooting guide. The recommended process for identifier{i} is restart and inspect logs.' for i in range(n)}
