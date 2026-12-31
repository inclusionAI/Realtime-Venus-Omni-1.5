import json,os,sys,hashlib,time,random
from pathlib import Path
BENCH = Path('__VENUS_BENCHMARK_ROOT__')
EVAL = BENCH / 'codes/onestreamer/Eval'
VIS = EVAL / 'Proactive_Eval/ViSpeak-Bench'
sys.path.insert(0, str(VIS / 'src'))
from vispeak.prompts import ACTIVE_TASKS
sys.path.insert(0,str(EVAL/'run_script'))
from common import atomic
from vispeak.scoring import response_is_in_time,build_prompt,parse_json_response,score_payload
from urllib.request import Request, build_opener, ProxyHandler
from urllib.error import HTTPError
import venus_kimi as kimi
from judge_protocol import JUDGE, MAX_TOKENS, fingerprint, payload


def fetch(messages, cap=MAX_TOKENS):
    body = json.dumps(payload(messages, cap), ensure_ascii=False).encode()
    req = Request(kimi.ENDPOINT, body, {"Content-Type": "application/json", "Authorization": "Bearer " + kimi.api_key()})
    with build_opener(ProxyHandler({}), kimi.RejectRedirects).open(req, timeout=120) as f:
        obj = json.load(f)
    c = obj['choices'][0]
    raw = c['message']['content']
    if (obj.get('model') != kimi.MODEL or not obj.get('id') or c.get('finish_reason') != 'stop' or not raw):
        raise ValueError('Unexpected or incomplete Kimi response')
    return dict(raw=raw, model=obj['model'], response_id=obj['id'], finish=c['finish_reason'],
                time=time.time(), fingerprint=fingerprint(messages, cap))


def checked(kind,raw):
    p=parse_json_response(raw)
    for field,top in {'gu':[('gesture',3),('context',2)],'aw':[('description',3),('advice',2)]}.get(kind,[('score',5)]):
        if isinstance(p[field],bool) or float(p[field]) not in range(top+1):raise ValueError('invalid field')
    return score_payload(kind,p)
