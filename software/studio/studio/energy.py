"""舵机总线电能统计（#2 Q2）：只消费 robot.state.power.servo_w，不碰硬件、不发命令。

口径：
- 只含舵机总线：robotd 用「电池电压 × 15 颗舵机电流和」估的功率，不含主板 / 摄像头 / 其它电路。
- robot.state 只在有人看页面时推（开着 Studio 网页时才有）；没推的时候不猜、不补，记为中断。
- 调用方只在收到新的 robot.state 帧时传入它的时间戳；同一帧重复读取不积分。
- 两次有效读数间隔超过 stale_s 秒，或中间出现过无效拍：这一段不积分，记进 missing_s。
- 其余按梯形法对功率积分成 Wh；「本次会话」从第一次拿到有效读数起，到 reset() 或 Studio 重启为止。
"""
import math

STALE_S = 2.0


def _w(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) and x >= 0


class ServoEnergy:
    def __init__(self, stale_s=STALE_S):
        self.stale_s = stale_s
        self.session = 0
        self.reset()

    def reset(self):
        self.session += 1
        self.wh = 0.0
        self.span_s = 0.0          # 真正积上分的秒数
        self.missing_s = 0.0       # 因为没数据 / 断流没积上分的秒数
        self.gaps = 0
        self.samples = 0
        self.peak_w = 0.0
        self.started_at = None     # 第一次拿到有效读数的时刻
        self._last_t = None
        self._last_w = None
        self._seen_t = None        # 最近一次有效读数（判断实时值还新不新）
        self._in_gap = False

    def feed(self, now, watts):
        """喂一帧：now 是这帧的采样时间戳，watts 是 servo_w；None / 负数 / 非数 = 这一帧没有可用遥测。

        同一帧只能喂一次；重复读取缓存由调用方先去重。"""
        if not _w(watts):
            if self._last_t is not None and not self._in_gap:
                self._in_gap = True
            self._seen_t = None
            return
        w = float(watts)
        if self.started_at is None:
            self.started_at = now
        if self._last_t is not None:
            dt = now - self._last_t
            if dt > 0:
                if dt <= self.stale_s and not self._in_gap:
                    self.wh += (self._last_w + w) / 2.0 * dt / 3600.0
                    self.span_s += dt
                else:
                    self.missing_s += dt
                    self.gaps += 1
        self._last_t, self._last_w, self._seen_t = now, w, now
        self._in_gap = False
        self.samples += 1
        self.peak_w = max(self.peak_w, w)

    def state(self):
        """设置页 / 累加器自身用：不依赖 now 的口径。"""
        return {"session": self.session, "wh": self.wh, "span_s": self.span_s, "missing_s": self.missing_s, "gaps": self.gaps,
                "samples": self.samples, "peak_w": self.peak_w}

    def view(self, now):
        """给页面 / API 的只读快照。available=False 表示从启动起还没拿到过一帧 power 遥测。"""
        if self.started_at is None:
            return {"session": self.session, "available": False, "w": None, "wh": 0.0, "avg_w": None, "span_s": 0,
                    "missing_s": 0, "gaps": 0, "peak_w": 0.0, "samples": 0}
        live = self._seen_t is not None and now - self._seen_t <= self.stale_s
        elapsed = max(0.0, now - self.started_at)
        missing = max(self.missing_s, elapsed - self.span_s)
        avg = self.wh * 3600.0 / self.span_s if self.span_s > 0 else None
        open_gap = self._last_t is not None and (self._in_gap or (self._seen_t is not None and now - self._seen_t > self.stale_s))
        return {"session": self.session, "available": True, "w": round(self._last_w, 3) if live else None,
                "wh": self.wh, "avg_w": round(avg, 3) if avg is not None else None,
                "span_s": int(round(self.span_s)), "missing_s": int(round(missing)),
                "gaps": self.gaps + (1 if open_gap else 0),
                "peak_w": round(self.peak_w, 3), "samples": self.samples}
