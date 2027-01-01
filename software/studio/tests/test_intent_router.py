# -*- coding: utf-8 -*-
"""中文意图路由（L1 规则 + L2 规范化）接入 Studio 的验收。

- 规则输出必须过真实 `RobotTools.validate()`（安全闸门不复制）。
- `AiService.handle()` chat 路径：规则命中覆盖云端 tool_calls；off-topic 不动作；
  规则未命中保留云端模型调用；英文等非中文消息不受影响。
"""
from __future__ import annotations

import tempfile
import unittest
from unittest.mock import AsyncMock

from studio.ai_service import AiService
from studio.ai_connections import AiError
from studio.ai_tools import RobotTools
from studio.intent_router import decide_route

SKILLS = {"roulade": 5, "kick_left": 5, "kick_right": 5, "sit_toggle": 5}

# (中文指令, 期望工具列表, 期望参数要点)
CASES = [
    ("站起来", ["duck_stand"], {}),
    ("坐下", ["duck_sit"], {}),
    ("坐", ["duck_sit"], {}),
    ("走一步", ["duck_step"], {"direction": "forward"}),
    ("往前走一小步", ["duck_step"], {"direction": "forward"}),
    ("向左转一圈", ["duck_spin"], {"direction": "left"}),
    ("向右转一圈", ["duck_spin"], {"direction": "right"}),
    ("转一圈", ["duck_spin"], {"direction": "left"}),
    ("前滚翻", ["duck_skill"], {"skill": "roulade"}),
    ("踢左腿", ["duck_skill"], {"skill": "kick_left"}),
    ("踢右腿", ["duck_skill"], {"skill": "kick_right"}),
    ("叫一声", ["duck_sound"], {"tag": "chirp"}),
    ("打个招呼", ["duck_sound"], {"tag": "greet"}),
    ("点点头", ["duck_nod"], {"amplitude": 0.2, "seconds": 0.6}),
    ("点点头三秒", ["duck_nod"], {"seconds": 3.0}),
    ("摇摇头", ["duck_shake"], {"amplitude": 0.2, "seconds": 0.6}),
    ("转头看左边", ["duck_head"], {"yaw": 0.3, "pitch": 0.0}),
    ("抬头", ["duck_head"], {"pitch": 0.2}),
    ("张嘴", ["duck_mouth"], {"opening": 0.8}),
    ("闭嘴", ["duck_mouth"], {"opening": 0.0}),
    ("别走了，停下", ["duck_stop"], {}),
    ("开始走路", ["duck_start_walk"], {}),
    ("往前走", ["duck_move"], {"vx": 0.05}),
    ("往后退", ["duck_move"], {"vx": -0.05}),
    ("站起来然后走一步再点点头", ["duck_stand", "duck_step", "duck_nod"], {"direction": "forward"}),
    ("站起来，然后转一圈，再叫一声", ["duck_stand", "duck_spin", "duck_sound"], {"direction": "left"}),
    ("走一步然后走一步再走一步", ["duck_step", "duck_step", "duck_step"], {"direction": "forward"}),
    ("点点头，点点头，点点头", ["duck_nod", "duck_nod", "duck_nod"], {"amplitude": 0.2}),
    ("停一下", ["duck_stop"], {}),
    ("停", ["duck_stop"], {}),
    ("起来", ["duck_stand"], {}),
    ("站", ["duck_stand"], {}),
    ("走", ["duck_start_walk"], {}),
    ("走两步", ["duck_step"], {"direction": "forward"}),
    ("趴下", ["duck_sit"], {}),
    ("往左走", ["duck_move"], {"vy": 0.05}),
    ("点一下头", ["duck_nod"], {"amplitude": 0.2}),
    ("歪个头", ["duck_head"], {}),
    ("摇一下头", ["duck_shake"], {}),
    ("叫", ["duck_sound"], {"tag": "chirp"}),
    ("立正", ["duck_stand"], {}),
    ("起身", ["duck_stand"], {}),
    ("蹲下来", ["duck_sit"], {}),
    ("歇一会儿", ["duck_sit"], {}),
    ("挪一下", ["duck_step"], {"direction": "forward"}),
    ("跨一步", ["duck_step"], {"direction": "forward"}),
    ("打住", ["duck_stop"], {}),
    ("翻个筋斗", ["duck_skill"], {"skill": "roulade"}),
    ("甩甩头", ["duck_shake"], {"amplitude": 0.2}),
    ("汪汪叫", ["duck_sound"], {"tag": "chirp"}),
    ("瞅瞅左边", ["duck_head"], {"yaw": 0.3}),
    ("点下头", ["duck_nod"], {"amplitude": 0.2}),
    ("转个身", ["duck_spin"], {"direction": "left"}),
    ("别往前走了", ["duck_stop"], {}),
    ("不要转圈", ["duck_stop"], {}),
    ("讲个故事吧", [], None),
    ("今天天气怎么样", [], None),
    ("你好", [], None),
    ("站起来然后走一步再点点头然后转一圈", [], None),
]


def validate_case(text: str, want_tools: list[str], want_args: dict | None):
    decision = decide_route(text)
    calls = decision.calls
    if not want_tools:
        return not calls, {"decision": decision.source, "calls": calls}
    if not decision.applied:
        return False, {"decision": decision.source}
    tools = RobotTools(state_dir=None)
    tools.enabled = True
    try:
        good = tools.validate(calls, SKILLS)
    except AiError as error:
        return False, {"validate_error": str(error)}
    names = [name for name, _ in good]
    if names != want_tools:
        return False, {"validated": names, "want_tools": want_tools}
    if want_args:
        merged = {}
        for _, args in good:
            merged.update(args)
        for key, value in want_args.items():
            if key in merged and merged[key] != value:
                return False, {"arg_mismatch": {key: [merged[key], value]}}
    return True, {"validated": names}


class RuleTableTests(unittest.TestCase):
    def test_rules_pass_real_validate(self):
        failures = []
        for text, want_tools, want_args in CASES:
            ok, detail = validate_case(text, want_tools, want_args)
            if not ok:
                failures.append((text, want_tools, detail))
        self.assertEqual(failures, [], f"{len(CASES) - len(failures)}/{len(CASES)} passed")

    def test_chinese_only_and_off_topic(self):
        self.assertFalse(decide_route("stand up please").applied, "English stays with the cloud model")
        self.assertFalse(decide_route("stand up and turn round").applied)
        rejected = decide_route("讲个故事")
        self.assertTrue(rejected.applied)
        self.assertEqual((rejected.source, rejected.calls), ("offtopic", []))
        too_many = decide_route("站起来然后走一步再点点头然后转一圈")
        self.assertEqual((too_many.applied, too_many.source, too_many.calls), (True, "too_many", []))

    def test_unmatched_chinese_falls_back_to_the_model(self):
        decision = decide_route("你好")
        self.assertEqual((decision.applied, decision.source), (False, "unmatched"))


class _Store:
    def private(self, *args):
        return {"name": "t", "base_url": "http://x", "model": "m", "auth_mode": "none", "revision": 1}, 0

    def finish(self, generation, value):
        return value


class ChatRouteTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.service = AiService(self.tmp.name)
        self.service.store = _Store()
        self.service.tts.start = AsyncMock(return_value={"started": False})
        self.service.tools.start = AsyncMock(return_value={"accepted": True})

    def tearDown(self):
        self.tmp.cleanup()

    async def chat(self, text: str, model_calls: list[dict]):
        self.service.tools.start.reset_mock()
        self.service.client.complete = lambda *a, **kw: {"text": "好的", "tool_calls": list(model_calls)}
        result = await self.service.handle({"op": "chat", "id": "a" * 24, "revision": 1,
                                            "messages": [{"role": "user", "content": text}]})
        calls = self.service.tools.start.call_args.args[0] if self.service.tools.start.await_count else []
        return result, calls

    @staticmethod
    def model_call(name: str):
        return {"function": {"name": name, "arguments": "{}"}}

    async def test_rule_overrides_wrong_model_call(self):
        result, calls = await self.chat("站起来", [self.model_call("duck_nod")])
        self.assertEqual([c["function"]["name"] for c in calls], ["duck_stand"])
        self.assertEqual(result["action"], {"accepted": True})

    async def test_rule_runs_when_cloud_returns_no_call(self):
        _, calls = await self.chat("转一圈", [])
        self.assertEqual([c["function"]["name"] for c in calls], ["duck_spin"])
        self.assertEqual(calls[0]["function"]["arguments"], '{"direction": "left"}')

    async def test_off_topic_refuses_even_when_model_proposes_an_action(self):
        result, calls = await self.chat("讲个故事", [self.model_call("duck_shake")])
        self.assertEqual(calls, [])
        self.assertIsNone(result["action"])
        self.service.tools.start.assert_not_awaited()

    async def test_more_than_three_actions_are_refused(self):
        result, calls = await self.chat("站起来然后走一步再点点头然后转一圈", [self.model_call("duck_nod")])
        self.assertEqual(calls, [])
        self.assertIsNone(result["action"])

    async def test_unmatched_and_non_chinese_keep_model_calls(self):
        for text in ("你好", "stand up"):
            _, calls = await self.chat(text, [self.model_call("duck_nod")])
            self.assertEqual([c["function"]["name"] for c in calls], ["duck_nod"], text)


if __name__ == "__main__":
    unittest.main()
