"""Deployed PA Delegate smoke cases."""

COMMAND = [
    "{python}", "smoke.py", "--output-dir", "{output}",
    "--flashlight-media", "{flashlight_media}", "--taobao-media", "{taobao_media}",
]
PROFILES = {
    "pa-delegate": {
        "source": "pa_delegate",
        "run": COMMAND,
        "smoke": COMMAND,
        "path_options": {
            "flashlight_media": "data/pa_delegate/flashlight.mp4",
            "taobao_media": "data/pa_delegate/taobao.mp4",
        },
    },
}
