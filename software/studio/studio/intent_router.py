# -*- coding: utf-8 -*-
"""中文本地意图路由：L1 规则表 + L2 参数规范化（规则表优先）。

从 `experiments/needle_router/router.py` 落地进 Studio，纯逻辑、零外部依赖。
设计对标 Studio 既有先例 `ai_service.py` 的 duck_spin 正则修正：
只信「已授权动作」+ 精确正则，不让模型自由发挥；参数一律走 L2 规范化。

接入方式（`ai_service.py` chat 路径，云端返回之后、`RobotTools.start()` 之前）：
  - 规则命中（含 2~3 动作组合句）→ 用规则结果覆盖云端 tool_calls（confirmed）
  - 规则明确做不到（讲故事/唱歌/开灯…）→ 不动作（拒答，不让模型把「做不到」答成动作）
  - 规则未覆盖 → 返回 None，保留云端模型给的调用（仍过 `RobotTools.validate()` 闸门）
  - 组合句超过 3 段 → 不动作（契约：一次最多 3 个动作，请用户拆句）
  - 仅对含中文的消息生效：英文等其它语言仍交给云端模型

契约（见 `19-中文动作上限契约.md`）：模型最多 3 个动作；规则表当主力。
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field


MAX_ACTIONS = 3   # 与 RobotTools.validate() 的「每次最多执行3个动作」一致

# ---------------------------------------------------------------- 数据结构

@dataclass
class Plan:
    """一次路由结果：工具名 + 已规范化参数 + 路由来源。"""
    tool: str
    args: dict
    source: str            # "rule" | "reject"
    matched: str = ""      # 命中的规则/文本片段，便于审计
    notes: list[str] = field(default_factory=list)


@dataclass
class RouteDecision:
    """`decide_route()` 的结论。

    applied=False → 本地规则不接管，调用方保留云端模型给的调用。
    applied=True  → 本地规则接管；`calls` 为空表示明确不动作（拒答）。
    """
    applied: bool
    calls: list[dict]
    source: str            # "rule" | "offtopic" | "too_many" | "not_chinese" | "unmatched"
    plans: list[Plan] = field(default_factory=list)


_CJK = re.compile(r'[\u4e00-\u9fff]')


# ---------------------------------------------------------------- L2 默认表
# 数值类参数的合法默认值（参考 voice_commands.py 的 NOD_AMP/SHAKE_AMP/HEAD_TICK 与 ai_tools.py 的 range）。
# 模型/正则给不出可信数值时一律回落到这里，绝不透传"猜出来"的浮点数。
NUM_DEFAULTS = {
    "duck_nod":    {"amplitude": 0.2, "seconds": 0.6},
    "duck_shake":  {"amplitude": 0.2, "seconds": 0.6},
    "duck_head":   {"yaw": 0.0, "pitch": 0.0, "seconds": 0.5},
    "duck_mouth":  {"opening": 0.8, "seconds": 0.5},
    "duck_move":   {"vx": 0.05, "vy": 0.0, "vyaw": 0.0, "seconds": 1.0},
}

# L2 数值范围（与 Studio ai_tools.py validate() 的 specs 逐项一致）
NUM_RANGES = {
    "duck_move":  {"vx": (-0.15, 0.15), "vy": (-0.1, 0.1), "vyaw": (-0.6, 0.6), "seconds": (0.2, 3.0)},
    "duck_shake": {"amplitude": (0.05, 0.25), "seconds": (0.2, 3.0)},
    "duck_nod":   {"amplitude": (0.05, 0.25), "seconds": (0.2, 3.0)},
    "duck_head":  {"yaw": (-0.6, 0.6), "pitch": (-0.3, 0.3), "seconds": (0.2, 2.0)},
    "duck_mouth": {"opening": (0.0, 1.0), "seconds": (0.2, 2.0)},
}

DIRECTIONS = ("forward", "backward", "left", "right", "turn_left", "turn_right")
SKILLS = ("roulade", "kick_left", "kick_right")
SOUNDS = ("alarm", "greet", "inquire", "peck", "chirp", "coo", "wheee")

# ---------------------------------------------------------------- L1 规则表
# 顺序 = 优先级。每条：pattern（中文正则，re.search）、handler（返回 Plan 或 None）。
# 规则命中即短路；所有规则都未命中 → reject（不猜）。
#
# 数值类动作（点头/摇头/转头/张嘴/走）的**幅度/时长**从文本里的量词解析（L2 预处理），
# 解析不到就用 NUM_DEFAULTS。枚举类（方向/技能/声音）用关键词落表。

# 明确「鸭子做不到」的说法：先于所有规则判死，避免落到模型后被答成 shake_head
# （2026-12-19 修 bug：「唱个歌」原来被模型答成 duck_shake_head，应直接不动作）
_OFFTOPIC = re.compile(
    r'(讲故事|讲个故事|讲笑话|讲个笑话|睡前故事|唱歌|唱首歌|唱个歌|放首歌|放点音乐|放音乐|来首歌|'
    r'天气|下雨|几点了|几点|星期几|叫什么名字|你多大了|你会做什么|'
    r'写诗|写一首诗|写个邮件|订外卖|订个外卖|订机票|叫个车|打车|'
    r'翻译|算一下|一加一|1加1|'
    r'开灯|关灯|打开灯|关掉灯|开空调|关空调|开电视|打开电视|关电视|开窗|关窗|打开窗户|把窗帘|拉窗帘|'
    r'音量|闹钟|提醒我|发个消息|打电话|拍照|股票|新闻|地图|导航|'
    r'倒杯水|倒水|按摩|跳舞|跳个舞|累不累|累吗)'
)

_CN_NUM = {"一": 1, "二": 2, "两": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9, "十": 10}


def _clamp(tool: str, key: str, value: float) -> float:
    lo, hi = NUM_RANGES[tool][key]
    return max(lo, min(hi, value))


def _parse_seconds(text: str) -> float | None:
    """从中文里抽时长：'三秒' / '3秒' / '两秒钟'。"""
    m = re.search(r'([一二两三四五六七八九十]|\d+(?:\.\d+)?)\s*秒', text)
    if not m:
        return None
    raw = m.group(1)
    if raw in _CN_NUM:
        return float(_CN_NUM[raw])
    try:
        return float(raw)
    except ValueError:
        return None


def _parse_degrees(text: str, default_amp: float = 0.2) -> float:
    """头部动作幅度：只认'幅度大/小'这类定性词，不给数字就不猜。"""
    if re.search(r'(大|狠狠|用力|最大)', text):
        return 0.25
    if re.search(r'(小|轻轻|轻微|一点)', text):
        return 0.1
    return default_amp


def _parse_direction(text: str, default: str = "left") -> str:
    """方向枚举落表。'向左/往左/左边/left' → left；没提就当 default（与 Studio duck_spin 先例一致）。"""
    if re.search(r'(右|right)', text, re.I):
        return "right"
    if re.search(r'(左|left)', text, re.I):
        return "left"
    return default


def _parse_step_direction(text: str) -> str:
    """duck_step 的 direction：六选一。"""
    if re.search(r'(向后|后退|往后|后退一步|backward|back)', text, re.I):
        return "backward"
    if re.search(r'(左转|向左转|往左转|turn\s*left)', text, re.I):
        return "turn_left"
    if re.search(r'(右转|向右转|往右转|turn\s*right)', text, re.I):
        return "turn_right"
    if re.search(r'(向左|往左|左移|左边走|left)', text, re.I):
        return "left"
    if re.search(r'(向右|往右|右移|右边走|right)', text, re.I):
        return "right"
    return "forward"  # "走一步/往前走" 默认 forward；英文 "walk forward one step" 也落这


def _parse_skill(text: str) -> str | None:
    if re.search(r'(前滚翻|翻跟头|翻个跟头|翻个筋斗|翻筋斗|打个滚|打个滚儿|滚一个|前翻|滚翻|翻身|打滚|roulade)', text, re.I):
        return "roulade"
    if re.search(r'(左脚?.*踢|踢.*左脚?|左腿.*踢|kick[_ ]?left)', text, re.I):
        return "kick_left"
    if re.search(r'(右脚?.*踢|踢.*右脚?|右腿.*踢|kick[_ ]?right)', text, re.I):
        return "kick_right"
    return None


def _parse_sound(text: str) -> str | None:
    if re.search(r'(打招呼|问好|问个好|greet)', text, re.I):
        return "greet"
    if re.search(r'(报警|警报|alarm)', text, re.I):
        return "alarm"
    if re.search(r'(问|疑问|inquire)', text, re.I):
        return "inquire"
    if re.search(r'(叫一声|叫一下|叫叫|嘎一声|嘎一下|叫唤|叫|chirp)', text, re.I):
        return "chirp"
    return None


# ---------------------------------------------------------------- 规则

def _strip(text: str) -> str:
    """只去标点和句首称呼/客套，**不剥离**尾字（'打个招呼' 的'呼'不能掉，'_rule_sound' 自己处理语气词）。"""
    t = re.sub(r'[\s，。！？、,.!?：:；;]', '', text)
    t = re.sub(r'^(请|帮我|给我|麻烦)+', '', t)
    return t


def _rule_stop(text: str) -> Plan | None:
    if re.search(r'(停下|停住|站住|停步|别走|不要走|别动|不要动|停一停|停一下|停下来|打住|等等|停手|^停$|^停吧$|stop|halt)', text, re.I):
        return Plan("duck_stop", {}, "rule", "stop")
    return None


# 否定 + 动作 → 停（2026-12-19 修 bug：「别往前走了」原来命中 duck_move，应为 duck_stop）
_NEG_STOP = re.compile(r'(别|不要|甭|勿|不许|不准|别再|别再给我).{0,4}(走|动|跑|转|前进|后退|迈|跨)')


def _rule_neg_stop(text: str) -> Plan | None:
    if _NEG_STOP.search(text):
        return Plan("duck_stop", {}, "rule", "neg_stop")
    return None


def _rule_stand(text: str) -> Plan | None:
    if re.search(r'(站起来|站起|起立|站好|站直|立正|起身|直起腰|起来|^站$|^站吧$|^站一下$|stand\s*up|stand)', text, re.I):
        return Plan("duck_stand", {}, "rule", "stand")
    return None


def _rule_sit(text: str) -> Plan | None:
    # 单字"坐"也认（与 voice_commands.py EXACT 的 '坐':'sit' 对齐），但不能吃掉"坐下/坐吧"以外的语义
    if re.search(r'(坐下|坐下来|坐吧|坐好|坐一坐|坐一下|坐会儿|坐一会儿|蹲下|蹲下来|趴下|趴一会|趴一会儿|歇会|歇一会|歇一会儿|^坐$|sit\s*down|sit)', text, re.I):
        return Plan("duck_sit", {}, "rule", "sit")
    return None


def _rule_spin(text: str) -> Plan | None:
    if re.search(r'(转一圈|转个圈|转圈|转个身|转个身子|原地转|转一个|转一下|360|spin)', text, re.I):
        return Plan("duck_spin", {"direction": _parse_direction(text)}, "rule", "spin")
    return None


def _rule_step(text: str) -> Plan | None:
    # 必须有"走一步/走一小步/向前走/往前走/迈一步/step"；不能吃掉"开始走路"（下面 start_walk 先匹配）
    # 注意 "往前走"（无"一步"）应走 move 规则，这里只认带"一步/几步/step"的明确步进
    if re.search(r'(走一步|走一小步|走两步|走几步|向前走一步|往前走一步|迈一步|迈步|跨一步|跨两步|挪一步|挪一下|step)', text, re.I):
        return Plan("duck_step", {"direction": _parse_step_direction(text)}, "rule", "step")
    return None


def _rule_start_walk(text: str) -> Plan | None:
    if re.search(r'(开始走|走起来|开始走步|^走$|^走吧$|^走一下$|start\s*walk)', text, re.I):
        return Plan("duck_start_walk", {}, "rule", "start_walk")
    return None


def _rule_skill(text: str) -> Plan | None:
    skill = _parse_skill(text)
    if skill:
        return Plan("duck_skill", {"skill": skill}, "rule", "skill")
    return None


def _rule_sound(text: str) -> Plan | None:
    if re.search(r'(打个招呼|打招呼|问好|问个好|greet)', text, re.I):
        return Plan("duck_sound", {"tag": "greet"}, "rule", "sound")
    if re.search(r'(报警|警报|alarm)', text, re.I):
        return Plan("duck_sound", {"tag": "alarm"}, "rule", "sound")
    if re.search(r'(叫一声|叫一下|叫叫|嘎一声|嘎一下|叫唤|学声鸭叫|汪汪叫|嘎嘎叫|^叫$|^叫吧$|chirp)', text, re.I):
        return Plan("duck_sound", {"tag": "chirp"}, "rule", "sound")
    if re.search(r'(问|疑问|inquire)', text, re.I):
        return Plan("duck_sound", {"tag": "inquire"}, "rule", "sound")
    return None


def _rule_nod(text: str) -> Plan | None:
    if re.search(r'(点头|点一下头|点下头|点个头|点一点头|nods?\s*(your\s*)?head|nod)', text, re.I):
        return Plan("duck_nod", {
            "amplitude": _parse_degrees(text, 0.2),
            "seconds": _parse_seconds(text) or 0.6,
        }, "rule", "nod")
    return None


def _rule_shake(text: str) -> Plan | None:
    if re.search(r'(摇头|摇摇头|摇一下头|摇个头|甩甩头|晃晃脑袋|晃脑袋|别摇|shake\s*(your\s*)?head|shake)', text, re.I):
        return Plan("duck_shake", {
            "amplitude": _parse_degrees(text, 0.2),
            "seconds": _parse_seconds(text) or 0.6,
        }, "rule", "shake")
    return None


def _rule_head(text: str) -> Plan | None:
    if re.search(r'(转头|转头看|歪头|歪一下头|歪个头|歪脑袋|扭头|抬头|低头|瞅瞅|瞅一眼|望一眼|看一眼|看看左|看看右|look\s*(to\s*the\s*)?left|turn\s*(your\s*)?head)', text, re.I):
        yaw = 0.0
        if re.search(r'(左|left)', text, re.I):
            yaw = 0.3
        elif re.search(r'(右|right)', text, re.I):
            yaw = -0.3
        if re.search(r'(抬头|向上|up)', text, re.I):
            pitch = 0.2
        elif re.search(r'(低头|向下|down)', text, re.I):
            pitch = -0.2
        else:
            pitch = 0.0
        return Plan("duck_head", {"yaw": yaw, "pitch": pitch,
                                  "seconds": _parse_seconds(text) or 0.5}, "rule", "head")
    return None


def _rule_mouth(text: str) -> Plan | None:
    if re.search(r'(张嘴|张嘴巴|张开嘴|闭嘴|mouth|open\s*(your\s*)?mouth)', text, re.I):
        opening = 0.0 if re.search(r'(闭|关|close)', text, re.I) else 0.8
        return Plan("duck_mouth", {"opening": opening, "seconds": _parse_seconds(text) or 0.5},
                    "rule", "mouth")
    return None


def _rule_move(text: str) -> Plan | None:
    # "往前走/往前走几步/往前走吧"（不是"走一步"那种 step）；"往前走一小步/往前走一步" 必须排除，归 step。
    if re.search(r'(往前走(?!一小步|一步)|往前(?!走一步|走一小步)|向前(?!走一步|走一小步)|前进|后退|往后退|move\s*(forward|backward))', text, re.I):
        vx = -0.05 if re.search(r'(后退|往后|backward|back)', text, re.I) else 0.05
        return Plan("duck_move", {"vx": vx, "vy": 0.0, "vyaw": 0.0,
                                  "seconds": _parse_seconds(text) or 1.0}, "rule", "move")
    # 左右走（Studio duck_move：vy 正=左移）："往左走/向左走/左移"；注意不能吃掉"向左走一步"(step，带"一步"必给 step)
    if re.search(r'(往左走(?!一步|一小步|两步|几步)|向左走(?!一步|一小步|两步|几步)|左移|往左移|move\s*left)', text, re.I):
        return Plan("duck_move", {"vx": 0.0, "vy": 0.05, "vyaw": 0.0,
                                  "seconds": _parse_seconds(text) or 1.0}, "rule", "move")
    if re.search(r'(往右走(?!一步|一小步|两步|几步)|向右走(?!一步|一小步|两步|几步)|右移|往右移|move\s*right)', text, re.I):
        return Plan("duck_move", {"vx": 0.0, "vy": -0.05, "vyaw": 0.0,
                                  "seconds": _parse_seconds(text) or 1.0}, "rule", "move")
    return None


# 顺序=优先级：具体 > 泛化；stop/stand/sit 等精确短语先于带参数的规则。
# 注意：手写顺序易错（如"往前走"要落 duck_move，不是 duck_step），改成**显式优先级 + 断言测试**。
RULES: list[tuple[str, "callable"]] = [
    ("neg_stop", _rule_neg_stop),   # 「别往前走」必须先于 move/step
    ("stop", _rule_stop),
    ("stand", _rule_stand),
    ("sit", _rule_sit),
    ("start_walk", _rule_start_walk),
    ("spin", _rule_spin),
    ("skill", _rule_skill),
    ("move", _rule_move),      # move 必须先于 step："往前走"是 move，"走一步"才是 step
    ("step", _rule_step),
    ("sound", _rule_sound),
    ("nod", _rule_nod),
    ("shake", _rule_shake),
    ("head", _rule_head),
    ("mouth", _rule_mouth),
]


# ---------------------------------------------------------------- 公开接口

def is_offtopic(text: str) -> bool:
    """明确超出鸭子能力的说法（讲故事/唱歌/查天气/开灯…）。

    这类句子**不要交给模型**——模型会把「做不到」答成 duck_shake_head（实测），
    而正确行为是「不动作 / 直接拒」。上层用 `decide_route()` 短路。
    """
    if not isinstance(text, str):
        return False
    return bool(_OFFTOPIC.search(_strip(text) or text))


def route_rules(text: str) -> Plan | None:
    """L1：纯正则路由。命中返回 Plan，未命中返回 None（由上层决定 reject 或交模型）。"""
    t = _strip(text)
    if not t:
        return None
    for name, fn in RULES:
        plan = fn(t)
        if plan:
            return plan
    return None


def normalize(plan: Plan) -> Plan:
    """L2：把 Plan 的参数按 NUM_DEFAULTS/NUM_RANGES 规范化。幂等。"""
    if plan.tool in NUM_DEFAULTS:
        merged = dict(NUM_DEFAULTS[plan.tool])
        merged.update(plan.args)
        for k, (lo, hi) in NUM_RANGES[plan.tool].items():
            v = merged.get(k)
            if not isinstance(v, (int, float)) or not (lo <= v <= hi):
                v = NUM_DEFAULTS[plan.tool][k]
                plan.notes.append(f"{k}={merged.get(k)!r} 越界/缺失→回落默认 {v}")
            merged[k] = v
        plan.args = merged
    # 枚举类兜底
    if plan.tool == "duck_step" and plan.args.get("direction") not in DIRECTIONS:
        plan.notes.append("direction 非法→forward")
        plan.args["direction"] = "forward"
    if plan.tool == "duck_skill" and plan.args.get("skill") not in SKILLS:
        plan.args["skill"] = "roulade"
    if plan.tool == "duck_sound" and plan.args.get("tag") not in SOUNDS:
        plan.args["tag"] = "chirp"
    if plan.tool == "duck_spin" and plan.args.get("direction") not in ("left", "right"):
        plan.args["direction"] = "left"
    return plan


def route(text: str) -> Plan | None:
    """L1+L2 一步到位。返回 None 表示不识别（应拒答/升级云端/交给 Vosk 精确口令兜底）。"""
    plan = route_rules(text)
    return normalize(plan) if plan else None


# 组合句分隔：'站起来然后走一步再点点头' → 3 段。与 voice_commands.py 的 SEQUENCE_WORDS 对齐。
_SEQ_SPLIT = re.compile(r'(?:然后|接着|之后|再(?![见看]|来)|,|，|、|;|；)')


def route_many(text: str) -> list[Plan]:
    """组合句：按顺序词拆分后逐段路由。任何一段不识别 → 整句拒绝（与 Vosk 精确口令"任一段未认清整次不执行"一致）。

    单段走 route()。返回 [] 表示拒绝。
    注意：分隔符用 "然后/接着/之后/再" 和标点；"别走了，停下" 的逗号会拆成两段，两段都→duck_stop 时合并为一个。
    """
    if not isinstance(text, str) or not text.strip():
        return []
    parts = [p for p in _SEQ_SPLIT.split(text) if p.strip()]
    plans: list[Plan] = []
    for part in parts:
        p = route(part)
        if p is None:
            return []
        # 相邻重复的 stop/同一动作合并（"别走了，停下"→ 只有一个 duck_stop）
        if plans and plans[-1].tool == p.tool and p.tool == "duck_stop":
            continue
        plans.append(p)
    if not plans or len(plans) > MAX_ACTIONS:   # Studio validate: 每次最多 3 个动作
        return []
    return plans


def to_tool_calls(plan: Plan) -> list[dict]:
    """把 Plan 转成 Studio `RobotTools.validate()` 接受的 OpenAI tool_call 形状。"""
    return [{"function": {"name": plan.tool, "arguments": json.dumps(plan.args or {})}}]


def decide_route(text: str) -> RouteDecision:
    """本地路由对一句用户消息的结论（规则表优先，见模块 docstring）。

    - 不含中文 → applied=False（交给云端模型）
    - 明确做不到 → applied=True, calls=[]（不动作）
    - 组合句超过 MAX_ACTIONS 段 → applied=True, calls=[]（请用户拆句）
    - 某段规则没命中 → applied=False（交给云端模型，仍过 validate 闸门）
    - 全部命中 → applied=True, calls=[规则生成的 tool_calls]
    """
    if not isinstance(text, str) or not text.strip() or not _CJK.search(text):
        return RouteDecision(False, [], "not_chinese")
    if is_offtopic(text):
        return RouteDecision(True, [], "offtopic")
    parts = [p for p in _SEQ_SPLIT.split(text) if p.strip()]
    plans: list[Plan] = []
    for part in parts:
        p = route(part)
        if p is None:
            return RouteDecision(False, [], "unmatched")
        if plans and plans[-1].tool == p.tool and p.tool == "duck_stop":
            continue
        plans.append(p)
    if len(plans) > MAX_ACTIONS:
        return RouteDecision(True, [], "too_many", plans)
    calls: list[dict] = []
    for plan in plans:
        calls.extend(to_tool_calls(plan))
    return RouteDecision(True, calls, "rule", plans)


def route_command(text: str) -> list[dict] | None:
    """便捷入口：本地规则接管时返回 tool_calls（空列表=不动作），否则 None（交给模型）。"""
    decision = decide_route(text)
    return decision.calls if decision.applied else None
