import re
from typing import Literal

EnergyUnit = Literal["eV/atom", "meV/atom", "kJ/mol"]

ELEMENT_ALIASES = {
    "Al": "aluminum|aluminium", "Ni": "nickel", "Cu": "copper", "Pd": "palladium",
    "Ag": "silver", "Pt": "platinum", "Au": "gold", "Si": "silicon", "Fe": "iron",
}
ORDINALS = {name: number for number, name in enumerate("一二三四五六七八九十", start=1)}


def control_intent(message: str) -> str | None:
    if re.search(r"(?:不要|不用|别|暂不|不必|无需)\s*(?:再)?(?:提交|计算|算|运行|执行|取消)|\b(?:do not|don['’]t|never)\s+(?:submit|calculate|compute|run|cancel)\b", message):
        return "no_action"
    if re.search(r"如何|怎么|为什么|什么是|区别|单位是什么|如果|假设|假如|\b(?:how|why|what if|suppose|hypothetically)\b", message):
        return "lookup"
    if re.search(r"^(?:请|帮我)?\s*(?:取消|停止)(?:这个|当前|刚才的|任务|计算|\s|[0-9a-f]|$)|^(?:please\s+)?(?:cancel|stop)\b", message):
        return "cancel_task"
    return None


def requested_energy_unit(message: str) -> EnergyUnit | None:
    if re.search(r"mev\s*/\s*(?:atom|原子)|每原子.*毫电子伏|毫电子伏\s*/\s*原子", message):
        return "meV/atom"
    if re.search(r"kj\s*/\s*mol|千焦\s*/\s*摩尔", message):
        return "kJ/mol"
    if re.search(r"每原子|ev\s*/\s*(?:atom|原子)|per\s+atom", message):
        return "eV/atom"
    return None


def batch_sample(message: str) -> int | None:
    match = re.search(r"上一批\s*第\s*([一二三四五六七八九十]|[1-9][0-9]{0,5})\s*(?:个|项|点)", message)
    if not match:
        return None
    ordinal = match.group(1)
    return int(ordinal) if ordinal.isascii() else ORDINALS[ordinal]
