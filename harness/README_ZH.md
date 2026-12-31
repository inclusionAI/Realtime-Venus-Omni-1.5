# Realtime-Venus-Omni-1.5 工具调用框架

[English](README.md) · **简体中文** · [网页 Demo](../demos/README_ZH.md)

Harness 让 Realtime-Venus-Omni-1.5 在对话中查汇率、查工作日，也能接入你自己的只读 API。

## 安装与试用

在包含 `harness/` 和 `demos/` 的目录运行。需要 Python 3.10 或更高版本。以下查询需要联网，无需 GPU 或 API Key。

```bash
python -m pip install ./harness
python -m harness call get_exchange_rate '{"amount":100,"from_currency":"USD","to_currency":"CNY"}'
python -m harness call check_workday '{"date":"这周六"}'
```

- `get_exchange_rate` 使用三字母货币代码，省略 `amount` 时按 1 单位换算。
- `check_workday` 按北京时间查询中国内地的放假和补班安排。`date` 可填「明天」「下周末」或 `2027-01-02`。

## 注册自己的工具

在项目根目录新建 `my_api.py`。下面的示例查询会议室容量。

```python
from harness import Fact, ToolError


def lookup_seats(code):
    return {"R301": 8, "R502": 12}.get(code)


def register(traces):
    @traces.trace(
        parameters={"room": "会议室编号，例如 R301。"},
        speak_fields=("room", "seats"),
        timeout_s=3,
    )
    def room_capacity(room: str) -> Fact:
        """查询会议室可容纳的人数。"""
        code = room.upper()
        seats = lookup_seats(code)
        if seats is None:
            raise ToolError("查不到这间会议室，请核对房间号。")
        return Fact(f"{code} 会议室能坐 {seats} 人。", {"room": code, "seats": seats})
```

将 `lookup_seats` 换成自己的查询，密钥留在服务端。`Fact` 的第一项是命令行回复，第二项是结构化结果。网页只把 `speak_fields` 指定的结果字段交给后端润色。

```bash
python -m harness.examples.call ./my_api.py room_capacity '{"room":"R301"}'
```

预期回复为「R301 会议室能坐 8 人」。

## 在网页中使用

按 [Demo 说明](../demos/README_ZH.md) 安装后，选择对应的启动命令。修改工具后重启网页服务。

```bash
# 单机，先设置 REALTIME_VENUS_MODEL_PATH
bash demos/start.sh --tools-module ./my_api.py

# 远程 GPU，保留模型服务和 SSH 隧道，在本机运行
bash demos/start.sh web --model-port 19325 --port 18039 --tools-module ./my_api.py
```

在右上角 **Agent** 选择后端，确认「可用工具」里有 `room_capacity`，开始对话并问「R301 会议室能坐几个人？」

网页中向 Codex 共享摄像头或上传视频画面需[单独授权](../demos/README_ZH.md#启用工具)，仅对下一次对话生效。使用 `open_omni(direct_general=True)` 集成时，默认不共享画面。获得用户授权后，按会话传入 `share_frames=True`。输入帧的临时副本随任务结束清理，工作目录中的成果保留。
