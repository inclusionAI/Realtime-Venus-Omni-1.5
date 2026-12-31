"""Read-only model verification. Do not run if upload is still in progress."""
from pathlib import Path
import os,time,hashlib,json,struct,sys
m=Path(os.environ['NEW']); w=json.loads((m/'model.safetensors.index.json').read_bytes())['weight_map']
unit=1<<20; step=64*unit
report=dict(model=str(m),checked=time.strftime('%F %T'),block_bytes=step,shards=[],repeated_blocks=[])
seen={}
for s in sorted(set(w.values())):
 path=m/s
 with path.open('rb') as f:
  n=struct.unpack('<Q',f.read(8))[0];d=json.loads(f.read(n));d.pop('__metadata__',None)
  stat=path.stat()
  assert set(d)=={k for k,v in w.items() if v==s} and stat.st_size==n+8+max(t['data_offsets'][1] for t in d.values())
  report['shards'].append(dict(name=s,size=stat.st_size,mtime_ns=stat.st_mtime_ns,header_bytes=n+8))
  for off in range(0,stat.st_size-step+1,step):
   f.seek(off); s1=f.read(4096)
   if len(set(s1))<20:continue
   key=hashlib.sha256(s1).hexdigest()
   if key not in seen:
    seen[key]=(path,off)
    continue
   other,start=seen[key]
   with other.open('rb') as g:
    g.seek(start);a=hashlib.sha256(g.read(step)).hexdigest()
   f.seek(off);b=hashlib.sha256(f.read(step)).hexdigest()
   if a==b:
    items=[k for k,t in d.items() if t['data_offsets'][0]+8+n<off+step and t['data_offsets'][1]+8+n>off]
    report['repeated_blocks'].append(dict(shard=s,offset_MiB=off//unit,identical_to_shard=other.name,identical_to_offset_MiB=start//unit,sha256=b,overlapping_tensors=items))
    print(s,off//unit,other.name,start//unit,b[:16],len(items),flush=True)
  assert path.stat().st_mtime_ns==stat.st_mtime_ns
report['contains_duplicate_header']=any(r['identical_to_offset_MiB']==0 for r in report['repeated_blocks'])
print('duplicate blocks',len(report['repeated_blocks']),'includes header',report['contains_duplicate_header'])
Path(sys.argv[1]).write_text(json.dumps(report,indent=2)+'\n')
if report['contains_duplicate_header']:sys.exit(2)
