import unittest

import numpy as np

from contact_quality import jitter
from score import grade_contact


def grade(rebound=0., ptp=0., rms=0., penetration=0., center_inside=0., base=1.):
    hold = dict(gap_peak_to_peak_mm=0., jaw_peak_to_peak_mm=[ptp, 0.],
                gap_highpass_rms_mm=0., jaw_highpass_rms_mm=[0., 0.], world_pad_highpass_rms_mm=[0., 0.])
    carry = dict(hold, world_pad_highpass_rms_mm=[0., rms])
    return grade_contact({
        "jitter": {"closing_rebound_mm": rebound, "airborne_hold": hold, "carry": carry},
        "penetration": {"pad_max_mm": penetration, "pad_center_inside_max_mm": center_inside},
    }, base)


class ContactScoring(unittest.TestCase):
    def test_rebound_only_after_touch_during_closure(self):
        for dt in (.001, .002):
            t = np.arange(round(5.45 / dt) + 1) * dt
            q = np.zeros((len(t), 9))
            q[(t > 1.0) & (t < 1.10), 7] = .002
            q[(t > 1.20) & (t < 1.24), 7] = .0008
            q[(t > 1.36) & (t < 1.40), 7] = .004
            j = jitter(t, q, np.zeros((len(t), 2, 3)), 1.16)
            self.assertAlmostEqual(j["closing_rebound_mm"], .8)
            self.assertLess(j["airborne_hold"]["gap_highpass_rms_mm"], 1e-8)

    def test_independent_deductions_and_common_motion(self):
        quiet = grade(rebound=.50, ptp=.020, rms=.005, penetration=.050)
        self.assertEqual(quiet["reward"], 1.)
        midway = grade(rebound=1., ptp=.060, rms=.0275, penetration=.275)
        self.assertAlmostEqual(midway["reward"], .85)
        self.assertTrue(midway["passed"])
        # A moving world pad can flag jitter even when both joint signals are quiet.
        pad_only = grade(rms=.050)
        self.assertEqual(pad_only["penalty_points"]["settled_jitter"], 8.)
        self.assertFalse(pad_only["passed"])

    def test_failure_gates_and_floor(self):
        self.assertFalse(grade(rebound=None)["passed"])
        self.assertEqual(grade(rebound=0.)["reward"], 1.)
        self.assertFalse(grade(rebound=1.50)["passed"])
        self.assertFalse(grade(penetration=.50)["passed"])
        self.assertEqual(grade(penetration=3.60, center_inside=.10)["reward"], 0.)
        self.assertEqual(grade(rebound=1.50, base=.02)["reward"], 0.)


if __name__ == "__main__":
    unittest.main()
