"""
qc_motion.py - checks BVH files for leg proportions AND motion quality.

Checks (each gives PASS / WARN / FAIL):
  legs      shin/thigh ratio and knee height (same rules as skeleton_qc.py)
  floor     do the feet reach the floor (not floating, not sinking)
  sink      % of frames where a foot goes more than 2 cm under the floor
  jitter    sudden jumps in leg joint angles (twitching / glitches)
  pop       sudden jumps in knee/ankle position (cm per frame)
  knee      knee bending the wrong way (backwards)
  slide     feet sliding while they should be planted
  upper     (only with --orig) upper body must be identical to the original

With --orig the fixed file is compared to its original, so you see if the fix made
things worse. Matching is by file name (the _legfix part is ignored).

Examples:
  python qc_motion.py fixed
  python qc_motion.py fixed --orig "G:\\My Drive\\...\\Actor_04" --out qc_fixed.csv
  python qc_motion.py "C:\\...\\Actor_04_restest" --out qc_retest.csv
"""
import argparse
import csv
import os
import re

import numpy as np

from bvh_lib import BVH, LEGS, foot_points, leg_lengths
from leg_fix_v2 import MAX_FLOAT_CM, estimate_float, detect_surfaces, foot_tracks, lowest_foot, planted, surface_under

ORDER = {"PASS": 0, "WARN": 1, "FAIL": 2}


def worst(*s):
    return max(s, key=lambda x: ORDER[x])


def rest_heights(b):
    """Knee height % and skeleton height from the rest pose."""
    pos = {}
    for j in b.order:
        p = b.parent[j]
        pos[j] = b.offset[j] if p is None else pos[p] + b.offset[j]
    ys = [v[1] for v in pos.values()]
    lo, hi = min(ys), max(ys)
    knee = np.mean([pos[LEGS[s][1]][1] for s in LEGS]) - lo
    return 100.0 * knee / (hi - lo), hi - lo


def rotvec(R):
    """Rotation vectors (F,3) in degrees from rotation matrices."""
    c = np.clip((np.trace(R, axis1=1, axis2=2) - 1) / 2, -1.0, 1.0)
    ang = np.arccos(c)
    v = np.stack([R[:, 2, 1] - R[:, 1, 2], R[:, 0, 2] - R[:, 2, 0], R[:, 1, 0] - R[:, 0, 1]], axis=1)
    s = np.sin(ang)
    v = v / np.where(s[:, None] > 1e-6, 2 * s[:, None], 1.0)
    return np.degrees(v * ang[:, None])


def angle_jerk(b, joints, limit=5.0):
    """Count frames where a joint's rotation speed changes by more than `limit` deg/frame."""
    spikes, frames = 0, b.motion.shape[0]
    for j in joints:
        R = b.local_rot(j)
        dR = R[1:] @ np.swapaxes(R[:-1], 1, 2)
        w = rotvec(dR)
        acc = np.linalg.norm(np.diff(w, axis=0), axis=1)
        spikes += int(np.sum(acc > limit))
    return spikes, frames


def knee_backward_pct(b):
    """% of leg-frames where the knee is clearly bent but points backwards (vs the toes)."""
    fp = foot_points(b)
    pos, _ = b.world([LEGS[s][2] for s in LEGS])
    backward, F = 0, b.motion.shape[0]
    for s in LEGS:
        up, kn, ft, toe = LEGS[s]
        H, K, A, T = pos[up], pos[kn], pos[ft], fp[toe]
        u = A - H
        u = u / np.maximum(np.linalg.norm(u, axis=1, keepdims=True), 1e-9)
        n = (K - H) - u * np.einsum("fi,fi->f", K - H, u)[:, None]
        bend = np.linalg.norm(n, axis=1)
        fwd = T - A
        fwd[:, 1] = 0
        dot = np.einsum("fi,fi->f", n, fwd)
        backward += int(np.sum((bend > 4.0) & (dot < 0)))
    return 100.0 * backward / (2 * F)


def ranges(idx):
    """[3,4,5,9] -> '3-5, 9' (first few ranges only)."""
    if len(idx) == 0:
        return ""
    out, a, p = [], idx[0], idx[0]
    for i in list(idx[1:]) + [None]:
        if i is None or i != p + 1:
            out.append(f"{a}-{p}" if a != p else f"{a}")
            if i is not None:
                a = i
        if i is not None:
            p = i
    return ", ".join(out[:5]) + (" ..." if len(out) > 5 else "")


def surface_checks(fixed, orig, tol=1.0):
    """Uses the ORIGINAL take to find floor/box tops, then checks the FIXED take never goes under them.
    Also: where the original toe was planted with the heel up, the fixed toe must not be lower."""
    fps = 1.0 / float(orig.lines[orig.frame_time_line].split()[-1])
    float_cm, _ = estimate_float(orig)
    surfaces = detect_surfaces(orig, float_cm)
    to, tf = foot_tracks(orig), foot_tracks(fixed)
    F = orig.motion.shape[0]
    box_bad = np.zeros(F, bool)
    toe_bad = np.zeros(F, bool)
    for s in LEGS:
        S = surface_under(surfaces, to[s]["low"], to[s]["toe"][:, [0, 2]])
        # only blame the fix: fixed foot deeper than both the surface and the original foot
        box_bad |= tf[s]["low"] < np.minimum(S, to[s]["low"]) - tol
        contact = planted(to[s]["toe"], fps) & (to[s]["heel_up"] > 2.5) & (to[s]["low"] - S < 3.0)
        toe_bad |= contact & (tf[s]["low"] < to[s]["low"] - tol)
    bad = np.where(box_bad | toe_bad)[0]
    return int(box_bad.sum()), int(toe_bad.sum()), ranges(bad)


def check(path, orig=None):
    b = BVH(path)
    F = b.motion.shape[0]
    th, sh = leg_lengths(b)
    ratio = sh / th
    knee_pct, skel_h = rest_heights(b)
    r = {"file": os.path.basename(path), "frames": F, "thigh_cm": round(th, 1), "shin_cm": round(sh, 1),
         "shin_thigh": round(ratio, 2), "knee_pct": round(knee_pct, 1), "skeleton_cm": round(skel_h, 1)}
    issues = []

    st_legs = "FAIL" if ratio < 0.75 or knee_pct < 22.5 else "WARN" if ratio < 0.85 or ratio > 1.15 or knee_pct < 24.5 else "PASS"
    if st_legs != "PASS":
        issues.append(f"legs: shin/thigh {ratio:.2f}, knee {knee_pct:.1f}%")

    fp = foot_points(b)
    low = np.min(np.stack([p[:, 1] for p in fp.values()], axis=1), axis=1)
    floor, on_boxes = estimate_float(b, floor_level=0.0)
    if floor < -MAX_FLOAT_CM:
        floor, on_boxes = float(np.percentile(low, 2)), 0
    r["floor_cm"] = round(floor, 1)
    r["stands_on_boxes_only"] = bool(on_boxes)
    st_floor = "FAIL" if abs(floor) > 6 else "WARN" if abs(floor) > 3 else "PASS"
    if st_floor != "PASS":
        issues.append(f"feet {'float' if floor > 0 else 'sink'} {abs(floor):.1f} cm")

    sink = 100.0 * float(np.mean(low < -2.0))
    r["sink_pct"] = round(sink, 1)
    st_sink = "FAIL" if sink > 5 else "WARN" if sink > 1 else "PASS"
    if st_sink != "PASS":
        issues.append(f"feet under floor in {sink:.1f}% of frames")

    leg_joints = [j for s in LEGS for j in LEGS[s][:3]]
    spikes, _ = angle_jerk(b, leg_joints)
    per1000 = 1000.0 * spikes / F
    r["angle_spikes_per_1000f"] = round(per1000, 1)

    pos, rot = b.world([LEGS[s][2] for s in LEGS])
    pops = 0
    for s in LEGS:
        for j in (LEGS[s][1], LEGS[s][2]):
            acc = np.linalg.norm(np.diff(pos[j], 2, axis=0), axis=1)
            pops += int(np.sum(acc > 2.0))
    r["position_pops"] = pops

    r["knee_backward_pct"] = round(knee_backward_pct(b), 1)

    slide = []
    fps = 1.0 / float(b.lines[b.frame_time_line].split()[-1])
    for s in LEGS:
        toe = fp[LEGS[s][3]]
        contact = toe[:, 1] < floor + 3.0
        v = np.linalg.norm(np.diff(toe[:, [0, 2]], axis=0), axis=1) * fps
        c = contact[1:] & contact[:-1]
        if c.sum() > 10:
            slide.append(float(np.percentile(v[c], 90)))
    r["slide_cm_s"] = round(max(slide), 1) if slide else ""

    st_upper = "PASS"
    o = None
    if orig:
        o = BVH(orig)
        r["orig"] = os.path.basename(orig)
        if o.motion.shape != b.motion.shape:
            st_upper = "FAIL"
            issues.append("frame count differs from original")
        else:
            keep = []
            for j, s0 in b.chan_start.items():
                if any(j == x for s in LEGS for x in LEGS[s][:3]) or j == b.root:
                    continue
                keep += list(range(s0, s0 + len(b.chan_names[j])))
            diff = float(np.max(np.abs(b.motion[:, keep] - o.motion[:, keep]))) if keep else 0.0
            r["upper_max_diff_deg"] = round(diff, 3)
            if diff > 0.01:
                st_upper = "FAIL"
                issues.append(f"upper body changed by {diff:.2f} deg")
            o_spikes, _ = angle_jerk(o, leg_joints)
            o_per = 1000.0 * o_spikes / F
            r["orig_angle_spikes_per_1000f"] = round(o_per, 1)
            r["orig_knee_backward_pct"] = round(knee_backward_pct(o), 1)

    base = r.get("orig_angle_spikes_per_1000f")
    if base is not None:
        st_jit = "FAIL" if per1000 > 2 * base + 20 else "WARN" if per1000 > 1.3 * base + 5 else "PASS"
    else:
        st_jit = "FAIL" if per1000 > 40 else "WARN" if per1000 > 15 else "PASS"
    if st_jit != "PASS":
        issues.append(f"leg jitter {per1000:.1f} spikes/1000 frames" + (f" (original {base:.1f})" if base is not None else ""))

    st_pop = "FAIL" if pops > 0.02 * F else "WARN" if pops > 0.005 * F else "PASS"
    if st_pop != "PASS":
        issues.append(f"{pops} knee/ankle position pops")

    kb = r["knee_backward_pct"]
    kb_base = r.get("orig_knee_backward_pct", 0.0)
    st_knee = "FAIL" if kb > kb_base + 5 else "WARN" if kb > kb_base + 1 else "PASS"
    if st_knee != "PASS":
        issues.append(f"knee bends backwards in {kb:.1f}% of frames" + (f" (original {kb_base:.1f}%)" if "orig_knee_backward_pct" in r else ""))

    sl = r["slide_cm_s"]
    st_slide = "PASS" if sl == "" or sl < 25 else "WARN" if sl < 50 else "FAIL"
    if st_slide != "PASS":
        issues.append(f"foot sliding {sl:.0f} cm/s")

    st_box, st_toe = "PASS", "PASS"
    if orig and o.motion.shape == b.motion.shape:
        box_bad, toe_bad, frames_bad = surface_checks(b, o)
        r["below_surface_frames"] = box_bad
        r["toe_contact_lost_frames"] = toe_bad
        r["problem_frames"] = frames_bad
        st_box = "FAIL" if box_bad > 0.002 * F else "WARN" if box_bad > 0 else "PASS"
        if box_bad:
            issues.append(f"foot below floor/box in {box_bad} frames ({frames_bad})")
        st_toe = "FAIL" if toe_bad > 0.002 * F else "WARN" if toe_bad > 0 else "PASS"
        if toe_bad:
            issues.append(f"toe pushed into surface while heel up in {toe_bad} frames")

    r["status"] = worst(st_legs, st_floor, st_sink, st_jit, st_pop, st_knee, st_slide, st_upper, st_box, st_toe)
    r["issues"] = "; ".join(issues)
    return r


LOG_MAP = {}


def load_logs(folders):
    """leg_fix_v2 logs say exactly which original each fixed file came from."""
    import csv
    for p in folders:
        if not os.path.isdir(p):
            continue
        for root, _, names in os.walk(p):
            for n in names:
                if n.startswith("leg_fix_v2_log") and n.endswith(".csv"):
                    with open(os.path.join(root, n), newline="", encoding="utf-8") as fh:
                        for row in csv.DictReader(fh):
                            LOG_MAP[os.path.normcase(os.path.basename(row["output"]))] = row["source"]


def find_orig(fixed_path, orig_arg):
    src = LOG_MAP.get(os.path.normcase(os.path.basename(fixed_path)))
    if src and os.path.exists(src):
        return src
    if not orig_arg:
        return None
    if os.path.isfile(orig_arg):
        return orig_arg
    want = re.sub(r"_legfix(_v\d+)?(_\d+)?$", "", os.path.splitext(os.path.basename(fixed_path))[0]) + ".bvh"
    for root, _, files in os.walk(orig_arg):
        if want in files:
            return os.path.join(root, want)
    return None


def main():
    ap = argparse.ArgumentParser(description="Motion-quality QC for BVH files.")
    ap.add_argument("inputs", nargs="+", help="BVH files or folders")
    ap.add_argument("--orig", help="original file or folder to compare against (matched by name)")
    ap.add_argument("--out", default="qc_motion_v2_report.csv")
    a = ap.parse_args()

    load_logs(a.inputs)
    files = []
    for p in a.inputs:
        if os.path.isdir(p):
            for root, dirs, names in os.walk(p):
                dirs.sort()
                files += [os.path.join(root, f) for f in sorted(names) if f.lower().endswith(".bvh")]
        else:
            files.append(p)

    rows, count = [], {"PASS": 0, "WARN": 0, "FAIL": 0}
    for i, f in enumerate(files, 1):
        try:
            r = check(f, find_orig(f, a.orig))
        except Exception as e:
            r = {"file": os.path.basename(f), "status": "FAIL", "issues": f"could not read: {e}"}
        r["action"] = os.path.basename(os.path.dirname(os.path.dirname(f)))
        r["actor"] = os.path.basename(os.path.dirname(f))
        rows.append(r)
        count[r["status"]] += 1
        print(f"[{i}/{len(files)}] {r['status']:<5} {r['file']}")
        if r.get("issues"):
            print(f"        {r['issues']}")

    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    out = a.out
    k = 2
    while os.path.exists(out):
        base, ext = os.path.splitext(a.out)
        out = f"{base}_{k}{ext}"
        k += 1
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print(f"\nSUMMARY: PASS {count['PASS']} | WARN {count['WARN']} | FAIL {count['FAIL']} | report: {out}")


if __name__ == "__main__":
    main()
