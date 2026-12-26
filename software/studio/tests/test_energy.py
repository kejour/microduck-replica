"""舵机总线电能累计（studio/energy.py）：梯形积分、断流不补、实时新鲜度、清零。"""
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE.parent / "deps")]

from studio.energy import ServoEnergy  # noqa: E402


class ServoEnergyTest(unittest.TestCase):
    def test_trapezoid_wh_avg_and_peak(self):
        e = ServoEnergy()
        for i, w in enumerate((2.0, 4.0, 4.0, 2.0)):        # 0..3 s，三个间隔各 1 s
            e.feed(float(i), w)
        # 梯形：3 + 4 + 3 = 10 W·s
        self.assertAlmostEqual(e.wh, 10.0 / 3600.0, places=9)
        self.assertEqual(e.span_s, 3.0)
        v = e.view(3.0)
        self.assertTrue(v["available"])
        self.assertEqual(v["w"], 2.0)
        self.assertAlmostEqual(v["avg_w"], round(10.0 / 3.0, 3), places=3)
        self.assertEqual(v["peak_w"], 4.0)
        self.assertEqual(v["gaps"], 0)
        self.assertEqual(v["missing_s"], 0)

    def test_no_data_from_start_is_unavailable_not_zero_watts(self):
        e = ServoEnergy()
        for i in range(5):
            e.feed(float(i), None)
        v = e.view(4.0)
        self.assertFalse(v["available"])
        self.assertIsNone(v["w"])
        self.assertEqual(v["wh"], 0.0)
        e.feed(5.0, float("nan"))
        e.feed(6.0, -1.0)
        e.feed(6.5, True)
        self.assertFalse(e.view(6.5)["available"])

    def test_gap_is_not_integrated(self):
        e = ServoEnergy()
        e.feed(0.0, 3.6)
        e.feed(1.0, 3.6)                                    # 积 1 s → 0.001 Wh
        e.feed(4.0, 3.6)                                    # 隔 3 s > 2 s：中断，不积分
        e.feed(5.0, 3.6)                                    # 再积 1 s
        self.assertAlmostEqual(e.wh, 3.6 * 2 / 3600.0, places=9)
        self.assertEqual(e.span_s, 2.0)
        self.assertEqual(e.gaps, 1)
        v = e.view(5.0)
        self.assertEqual(v["missing_s"], 3)
        self.assertEqual(v["gaps"], 1)

    def test_one_bad_tick_breaks_the_segment(self):
        e = ServoEnergy()
        for i, w in enumerate((2.0, 2.0, None, 2.0, 2.0)):
            e.feed(float(i), w)
        self.assertAlmostEqual(e.wh, 2.0 * 2 / 3600.0, places=9)   # 只积 0–1 与 3–4
        self.assertEqual(e.span_s, 2.0)
        self.assertEqual(e.gaps, 1)
        self.assertEqual(e.view(4.0)["missing_s"], 2)

    def test_realtime_watts_go_stale_and_missing_grows(self):
        e = ServoEnergy()
        e.feed(0.0, 5.0)
        e.feed(1.0, 5.0)
        v = e.view(3.1)
        self.assertIsNone(v["w"])                           # 超过 2 s 没新帧：不拿旧值当实时
        self.assertEqual(v["missing_s"], 2)
        self.assertEqual(v["gaps"], 1)
        self.assertEqual(v["wh"], 5.0 / 3600.0)

    def test_reset_clears_session(self):
        e = ServoEnergy()
        e.feed(0.0, 4.0)
        e.feed(1.0, 4.0)
        e.reset()
        self.assertFalse(e.view(1.0)["available"])
        self.assertEqual(e.state()["wh"], 0.0)
        self.assertEqual(e.samples, 0)
        e.feed(2.0, 1.0)                                    # 清零后重新起算
        e.feed(3.0, 1.0)
        self.assertAlmostEqual(e.wh, 1.0 / 3600.0, places=9)
        self.assertEqual(e.view(3.0)["span_s"], 1)


if __name__ == "__main__":
    unittest.main()
