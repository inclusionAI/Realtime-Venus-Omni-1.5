from base import *
def bridge():
 import transformers
 assert transformers.__version__=='4.57.1'
 from transformers.models.whisper.modeling_whisper import WhisperAttention
 from transformers.cache_utils import DynamicCache
 if not hasattr(DynamicCache,'get_usable_length'):
  DynamicCache.get_usable_length=lambda self,new_seq_length,layer_idx=0:self.get_seq_length(layer_idx)
 old=WhisperAttention.forward
 def forward(self,*args,**kwargs):
  cache=kwargs.pop('past_key_value',None)
  kwargs.setdefault('past_key_values',cache)
  value,attn=old(self,*args,**kwargs)
  return value,attn,kwargs['past_key_values']
 WhisperAttention.forward=forward
