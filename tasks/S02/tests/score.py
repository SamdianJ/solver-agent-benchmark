"""Score measured motion and applied body wrenches independently of the submitted solver."""
import json
from pathlib import Path
import sys
import numpy as np

from contact_quality import diagnose


# Millimetres at which the linear deduction starts and saturates.
CONTACT_BANDS_MM = {
    "initial_rebound": (.50, 1.50),
    "hold_peak_to_peak": (.020, .100),
    "hold_highpass_rms": (.005, .050),
    "pad_penetration": (.050, .500),
}
MAX_PENALTY_POINTS = {"initial_rebound": 10., "settled_jitter": 8., "pad_penetration": 12.}


def fraction(metric, value):
    low, high = CONTACT_BANDS_MM[metric]
    return float(np.clip((value - low) / (high - low), 0., 1.))


def grade_contact(quality, base_reward):
    jitter, depths = quality["jitter"], quality["penetration"]
    hold = jitter["airborne_hold"]
    peak_to_peak = max(hold["gap_peak_to_peak_mm"], *hold["jaw_peak_to_peak_mm"])
    rms = max(max(window["gap_highpass_rms_mm"], *window["jaw_highpass_rms_mm"],
                  *window["world_pad_highpass_rms_mm"]) for window in (hold, jitter["carry"]))
    rebound = jitter["closing_rebound_mm"]
    fractions = {
        "initial_rebound": fraction("initial_rebound", rebound) if rebound is not None else 0.,
        "settled_jitter": max(fraction("hold_peak_to_peak", peak_to_peak), fraction("hold_highpass_rms", rms)),
        "pad_penetration": fraction("pad_penetration", depths["pad_max_mm"]),
    }
    penalties = {name: value * MAX_PENALTY_POINTS[name] for name, value in fractions.items()}
    center_inside = depths["pad_center_inside_max_mm"] > 0.
    return {
        "base_reward": base_reward, "penalty_points": penalties,
        "settled_peak_to_peak_mm": peak_to_peak, "settled_highpass_rms_mm": rms,
        "center_inside_hard_failure": center_inside,
        "passed": rebound is not None and not center_inside and max(fractions.values()) < 1.,
        "reward": 0. if center_inside else max(0., base_reward - sum(penalties.values()) / 100.),
    }


def measure(file, urdf=None):
    if urdf is None:
        urdf = Path(__file__).resolve().parents[1] / "environment/assets/fr3_hand.urdf"
    with np.load(file, allow_pickle=False) as a:
        t, points, rest, goal = a["t"], a["points"].astype(float), a["rest"], a["goal"]
        q, wrench, opening = a["joints"], a["wrench"], a["opening_force"]
        edges, lengths, rad, table = a["edges"], a["lengths"], float(a["radius"]), float(a["table"])
        dt = float(t[1]-t[0])
        if (points.shape != (len(t),len(rest),3) or q.shape != (len(t),9)
                or wrench.shape != (len(t)-1,2,6) or abs(t[-1]-5.45)>.0011
                or not np.allclose(np.diff(t),dt) or not np.allclose(points[0],rest,atol=1e-6)
                or not all(np.isfinite(x).all() for x in (t,points,q,wrench,opening))):
            raise ValueError("Invalid replay")
        center = points.mean(1)
        carry = (t>=2.40)&(t<=3.45)
        after = t>=5.20
        err = float(np.linalg.norm(center[after]-goal,axis=1).max())
        clearance = float(points[carry,:,2].min()-rad-table)
        hand_gap = float(q[carry,7:].sum(axis=1).mean())
        loads = opening[carry[:-1]].mean(axis=0)
        mass = float(a["mass"])
        weight = mass*9.81
        i,k = np.flatnonzero(carry)[[0,-1]]
        # Integrate ALL finger forces over the unsupported interval, with velocities
        # reconstructed from point motion. Internal pair constraints cancel in total momentum.
        dv = (center[k]-center[k-1]-center[i]+center[i-1])/dt
        required = mass*dv + np.array([0.,0., weight*(k-i)*dt])
        transmitted = dt*wrench[i:k,:,:3].sum(axis=(0,1))
        imbalance = float(np.linalg.norm(required+transmitted)/(weight*(k-i)*dt))
        peak_strain = 0.
        for block in np.array_split(points,16):
            strain = np.linalg.norm(block[:,edges[:,1]]-block[:,edges[:,0]],axis=2)/lengths-1.
            peak_strain=max(peak_strain,float(np.max(np.abs(strain))))
        speed = float(np.linalg.norm(np.diff(center[after],axis=0)/dt,axis=1).max())
        residual = float(np.linalg.norm(wrench[after[:-1],:,:3],axis=2).max())
        penetration = max(0.,float(table+rad-points[:,:,2].min()))
        direct = goal[:2]-rest.mean(0)[:2]
        progress = float(np.dot(center[round(3.55/dt),:2]-rest.mean(0)[:2],direct)/np.dot(direct,direct))
        released = bool(speed<.005 and residual<.02 and q[after,7:].sum(axis=1).min()>.060)
        feedback = bool(min(loads)>.25 and hand_gap>.014 and imbalance<.10)
        clip = lambda value: float(np.clip(value,0.,1.))
        reward = (.25*clip(clearance/.080)+.15*clip(progress)+.25*clip(1.-err/.040)*released+
                  .25*min(clip(min(loads)/.5),clip((hand_gap-.010)/.005),clip(1.-imbalance/.25))+
                  .10*clip(1.-max(0.,peak_strain-.15)/.6))
        if clearance<.04: reward=min(reward,.25)
        if not feedback: reward=min(reward,.45)
        if penetration>.004 or np.abs(points-rest).max()>.7: reward=0.
        success = bool(clearance>=.080 and progress>=.9 and err<=.010 and released and feedback
                       and peak_strain<=.30 and penetration<=.004)
        quality = diagnose(t, q, points, a["pads"], rad, urdf)
        contact_score = grade_contact(quality, reward)
        return dict(contact_quality=quality, contact_score=contact_score,
                    reward=contact_score["reward"],success=success and contact_score["passed"],carry_clearance_mm=1000*clearance,
                    transport_fraction=progress,release_target_error_mm=1000*err,release_settled=released,
                    final_speed_mm_s=1000*speed,hold_gap_mm=1000*hand_gap,opening_force_N=loads.tolist(),
                    support_impulse_error_fraction=imbalance,peak_edge_strain=peak_strain,
                    max_table_penetration_mm=1000*penetration)


if __name__=="__main__":
    print(json.dumps(measure(Path(sys.argv[1])),indent=2,allow_nan=False))
