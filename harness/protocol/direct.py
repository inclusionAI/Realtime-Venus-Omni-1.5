"""Conservative, local interpretation of the PA model's ask_backend task.

Never attach ambient camera data to arbitrary tasks. New goals use independent
threads. Only explicit follow-ups can resume the last available thread.
"""

import re


_CAMERA = re.compile(
    r"(?:根据|参考|分析|识别|看(?:看)?|描述|读取)(?:一下)?(?:这张图(?:片)?|这段视频|"
    r"(?:当前|眼前|此刻|刚刚|刚才|镜头|摄像头)的?画面)|"
    r"(?:摄像头|镜头|当前画面|这张图(?:片)?|这幅图|这段视频)(?:里|中|上|前)|"
    r"\b(?:look at|show|analy[sz]e|describe|inspect|read|use|using|from|based on|in)\s+"
    r"(?:(?:the|this|my|our|your)\s+)?(?:current frame|camera (?:feed|view)|image|video|picture)\b|"
    r"\bwhat(?:'s| is) (?:on )?(?:the |my )?camera (?:showing|seeing)\b",
    re.I,
)
_FOLLOWUP = re.compile(
    r"^(?:请|帮我)?(?:(?:继续|接着)(?:上(?:一)?个任务|上次|刚才|刚刚|之前)|"
    r"(?:基于|接续|沿用|修改|更新|调整|补充)(?:上一个|刚才|刚刚|之前)|"
    r"在(?:上一个|刚才|刚刚|之前).{0,40}基础上|"
    r"(?:please )?(?:continue|resume|follow up on|update) (?:the )?(?:last|previous|same)\b)",
    re.I,
)
_PROGRESS = re.compile(
    r"^(?:请|帮我)?(?:(?:查(?:询|看|一下)?|看一下|汇报|报告|告诉我)(?:一下)?"
    r"(?:(?:刚刚|刚才|上一个|上一项|之前).{0,35}|(?:后台|当前)?任务)?(?:的)?(?:进度|进展|任务状态)|"
    r"(?:(?:刚刚|刚才|上一个|上一项|之前).{0,30}|(?:后台|当前)?任务)?(?:的)?"
    r"(?:进度|进展)(?:如何|怎么样|到哪了|怎样|呢)|"
    r"(?:刚刚|刚才|之前|上一个)?(?:的)?(?:任务)?(?:好了没|完成了吗|做好了吗|还要多久|到哪一步了)|"
    r"(?:any (?:updates?|progress)|how is it going|are you (?:done|still working)|"
    r"(?:check |report )?(?:the )?(?:task )?(?:progress|status)(?: of (?:the )?(?:last|previous) task)?))"
    r"[。！？.?! ]*$",
    re.I,
)


def wants_camera(task):
    if re.search(r"(?:别|不要|不必|无需|不用|禁止).{0,12}(?:摄像头|镜头|画面|图|视频)|"
                 r"\b(?:do not|don't|without)\b.{0,40}\b(?:camera|frame|image|video)\b", task, re.I):
        return False
    # Code literals and quoted phrases are text, not instructions to use a camera.
    task = re.sub(r"`[^`]*`|“[^”]*”|「[^」]*」|\"[^\"]*\"|‘[^’]*’|'[^']*'", " ", task)
    return bool(_CAMERA.search(task))


def is_followup(task):
    return bool(_FOLLOWUP.search(task))


def is_progress(task):
    return bool(_PROGRESS.fullmatch(task))
