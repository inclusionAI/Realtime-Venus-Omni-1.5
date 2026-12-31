"""Shared request pacing for the Kimi-K3 judge."""
import time,datetime,email.utils,threading,json,re
class Paced:
    def __init__(self):
        self.lock=threading.Lock()
        self.gap=1.5
        self.due=time.monotonic()
        self.good=0
        self.last_cut=0.
    def wait(self,cooldown=0):
        if cooldown:
            with self.lock:self.due=max(self.due,time.monotonic()+cooldown)
            return
        while True:
            with self.lock:
                now=time.monotonic()
                if now>=self.due:
                    self.due=now+self.gap
                    return
                delay=self.due-now
            time.sleep(min(3,delay))
    def feedback(self,success,delay=0):
        with self.lock:
            now=time.monotonic()
            if success:
                self.good+=1
                if self.good>=8:
                    self.gap=max(1.25,self.gap*.90)
                    self.good=0
            else:
                self.good=0
                if now-self.last_cut>7.9:
                    self.gap=min(6.0,self.gap*1.20)
                    self.last_cut=now
                self.due=max(self.due,now+max(8,delay))
            return round(self.gap,3)
def limit_info(e):
    value=e.headers.get('Retry-After','0')
    try:delay=float(value)
    except ValueError:
        try:delay=email.utils.parsedate_to_datetime(value).timestamp()-time.time()
        except Exception:delay=0
    try:
        body=json.loads(e.read(16384))
        err=body.get('error',body)
        msg=str(err.get('message','')).lower()
        name=str(err.get('code','')).lower()
    except Exception:
        msg=name=''
    if name not in ('rate_limit_exceeded','rate_limit','429','insufficient_quota','too_many_requests','model_overloaded','throttling','quota_exceeded','request_limit_exceeded'):
        name='other'
    indicators=[i for i in ('minute','token','rpm','tpm','day','daily','limit','quota','busy','overload','capacity','concurr','模型','限流','配额','分钟','每日','并发','繁忙','频率','次数','额度') if i in msg]
    return dict(delay=max(0,delay),category=name,indicators=indicators)
