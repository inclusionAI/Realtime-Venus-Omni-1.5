"""Lossless selected-source-frame cache; one FFmpeg decode per item, no FPS resampling.

All codecs use one RGB backend, including AV1 that clean Decord cannot open.
The independently audited real decoded-frame PTS maps index to media time.
"""
from __future__ import annotations
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
from interaction_protocol import sha,digest,atomic_new

def image_info(image):
    assert image.mode=='RGB'
    return dict(mode='RGB',size=list(image.size),pixel_sha256=hashlib.sha256(image.tobytes()).hexdigest())

def balanced_select_expression(indices):
    """Same exact index predicate, with logarithmic FFmpeg parser depth."""
    assert indices and all(type(i) is int and i>=0 for i in indices)
    assert indices==sorted(set(indices))
    def join(start,end):
        if end-start==1:return 'eq(n\\,'+str(indices[start])+')'
        middle=(start+end)//2
        return '('+join(start,middle)+'+'+join(middle,end)+')'
    return 'select='+join(0,len(indices))

class SourceFrames:
    def __init__(self,item):
        from PIL import Image
        self.video=item['video'];self.path=Path(self.video['path']);s=self.path.stat()
        assert (s.st_size,s.st_mtime_ns)==(self.video['source_size'],self.video['source_mtime_ns'])
        assert sha(self.video['metadata_path'])==self.video['metadata_sha256']
        self.metadata=json.loads(Path(self.video['metadata_path']).read_bytes())
        assert self.metadata['verified'] and self.metadata['average_FPS_used_for_indexing'] is False
        self.indices=sorted({u['source_frame_index'] for u in item['units']})
        self.key=digest(dict(video=self.video,indices=self.indices,backend='ffmpeg_select_rgb_png_v1'))
        cache=Path(os.environ.get('INTERACTION_NATIVE_FRAME_CACHE','work/interactionbench/frame_cache'))
        cache.mkdir(parents=True,exist_ok=True);self.root=cache/self.key
        with (cache/(self.key+'.lock')).open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            if not (self.root/'COMPLETE.json').exists():
                assert not self.root.exists(),'Incomplete cache retained; use a new isolated cache root after review'
                temporary=cache/(self.key+'.tmp.'+str(os.getpid()));temporary.mkdir()
                vf=balanced_select_expression(self.indices)
                argv=[os.getenv('VENUS_FFMPEG', 'ffmpeg'),'-nostdin','-v','error','-threads','2','-filter_threads','1','-i',str(self.path),'-vf',vf,
                    '-fps_mode','passthrough','-frames:v',str(len(self.indices)),'-threads:v','1','-pix_fmt','rgb24',str(temporary/'frame_%06d.png')]
                # Only this independently verified static FFmpeg child has a
                # clean linker environment. The model retains its runtime environment.
                child_env=dict(os.environ,LD_LIBRARY_PATH='')
                result=subprocess.run(argv,env=child_env,stdin=subprocess.DEVNULL,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
                assert result.returncode==0,result.stderr[-4000:]
                files=sorted(temporary.glob('frame_*.png'));assert len(files)==len(self.indices)
                entries={}
                for index,path in zip(self.indices,files):
                    with Image.open(path) as image:info=image_info(image.convert('RGB'))
                    entries[str(index)]=dict(file=path.name,sha256=sha(path),image=info)
                atomic_new(temporary/'COMPLETE.json',dict(verified=True,cache_key=self.key,video=self.video,
                    indices=self.indices,entries=entries,argv=argv,RGB_backend='ffmpeg_select_rgb_png_v1',
                    ffmpeg_version=subprocess.check_output([argv[0],'-version'],env=child_env,text=True).splitlines()[0],source_frames_resampled=False))
                temporary.rename(self.root)
        self.receipt=json.loads((self.root/'COMPLETE.json').read_bytes())
        assert self.receipt['cache_key']==self.key and self.receipt['indices']==self.indices

    def frame(self,unit):
        from PIL import Image
        from adapters.minicpmo45_av import aspect_preserving_area_size
        index=unit['source_frame_index'];entry=self.receipt['entries'][str(index)]
        file=self.root/entry['file'];assert sha(file)==entry['sha256']
        with Image.open(file) as source:raw=source.convert('RGB')
        assert image_info(raw)==entry['image']
        assert self.metadata['frame_start_times_s'][index]==unit['source_frame_time']
        assert unit['source_frame_time']+self.metadata['raw_first_start_s']==unit['source_frame_pts_raw']
        assert unit['source_frame_time']<=min(unit['sample_time'],self.video['source_eof'])
        width,height=aspect_preserving_area_size(raw.size,448)
        fed=raw.resize((width,height),resample=Image.Resampling.BICUBIC) if raw.size!=(width,height) else raw.copy()
        return fed,dict(source_frame_index=index,source_frame_time=unit['source_frame_time'],source_frame_pts_raw=unit['source_frame_pts_raw'],
            source_image=image_info(raw),fed_image=image_info(fed),RGB_backend='ffmpeg_select_rgb_png_v1',
            cache_receipt_sha256=sha(self.root/'COMPLETE.json'),source_frame_reused=unit['source_frame_reused'],EOF_hold=unit['EOF_hold'])

    def close(self):pass
