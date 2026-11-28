import argparse,json
from pathlib import Path
from engine import SearchEngine,NeuralEncoder

def main():
 p=argparse.ArgumentParser();p.add_argument('--db',default='index.sqlite');p.add_argument('--neural',action='store_true');sub=p.add_subparsers(dest='command',required=True)
 a=sub.add_parser('index');a.add_argument('folder');a=sub.add_parser('query');a.add_argument('question');a.add_argument('--k',type=int,default=3)
 a=p.parse_args();e=SearchEngine(a.db,NeuralEncoder() if a.neural else None)
 try:
  if a.command=='index':
   files={str(f.relative_to(a.folder)):f.read_text(encoding='utf8') for f in Path(a.folder).rglob('*') if f.is_file() and f.suffix in ('.txt','.md')};e.ingest(files);print(f'{len(files)} files indexed')
  else:print(json.dumps(e.answer(a.question,a.k),indent=2))
 finally:e.close()
if __name__=='__main__':main()
