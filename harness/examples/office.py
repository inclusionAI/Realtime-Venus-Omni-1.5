"""Three read-only example APIs using fictional office data. Replace the function bodies with your SDK."""

import re

from harness.protocol import Fact, ToolError, Traces

traces = Traces()

_DESKS = {("A", "3"): ("A-301", "A-307"), ("B", "2"): (), ("B", "5"): ("B-518",)}
_ASSETS = {
    "V101": ("笔记本电脑", "在用"),
    "V202": ("扩展坞", "在用"),
    "V303": ("显示器", "维修中"),
}
_ASSIGNED = {"E001": ("V101", "V202"), "E002": ("V303",)}


@traces.trace(
    parameters={
        "building_code": "楼栋字母，A栋传 A，B栋传 B",
        "floor_code": "楼层数字，三楼传 3，二楼传 2",
    }
)
def check_desk_availability(building_code: str, floor_code: str) -> str:
    """查询指定楼栋和楼层的空闲工位。"""
    key = building_code.upper(), floor_code
    if not re.fullmatch(r"[A-Z]", key[0]) or not re.fullmatch(r"[0-9]{1,3}", key[1]):
        raise ToolError("楼栋或楼层格式不正确，请确认楼栋字母和楼层数字。")
    if key not in _DESKS:
        raise ToolError(
            f"未收录 {key[0]} 栋 {key[1]} 层，无法判断是否有空位。请确认楼栋和楼层。"
        )
    available = _DESKS[key]
    summary = "、".join(available)
    return (
        f"{key[0]} 栋 {key[1]} 层空闲工位为{summary}。"
        if available
        else f"{key[0]} 栋 {key[1]} 层暂无空闲工位。"
    )


@traces.trace(
    parameters={"employee_id": "员工编号，例如 E001"},
    related_to=lambda args, task: (
        "领用" in task and args["employee_id"].upper() in task.upper()
    ),
)
async def get_employee_assets(employee_id: str) -> str:
    """查询员工名下的设备和资产编号。"""
    employee_id = employee_id.replace(" ", "").upper()
    if not re.fullmatch(r"E[0-9]{3}", employee_id):
        raise ToolError("员工编号格式不符，无法查询设备。请确认 E 开头的三位数字编号。")
    tags = _ASSIGNED.get(employee_id)
    if tags is None:
        raise ToolError(f"未收录员工 {employee_id}，无法确定名下设备。请核对编号。")
    devices = "、".join(f"{_ASSETS[tag][0]} {tag}" for tag in tags)
    return f"{employee_id} 名下有{devices}。"


@traces.trace(timeout_s=3, parameters={"asset_tag": "资产编号，例如 V202"})
def get_asset_record(asset_tag: str) -> Fact:
    """按资产编号查询设备类型及使用状态。"""
    tag = asset_tag.replace(" ", "").upper()
    if not re.fullmatch(r"V[0-9]{3}", tag):
        raise ToolError("资产编号格式不符，请确认 V 开头的三位数字编号。")
    if tag not in _ASSETS:
        raise ToolError(f"查不到 {tag} 的资产记录，无法确认设备状态。请核对资产编号。")
    name, status = _ASSETS[tag]
    return Fact(f"{tag} 是{name}，目前{status}。", {"asset_tag": tag, "status": status})
