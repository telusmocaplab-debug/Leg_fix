"""
leg_fix.py - fix short-shin / long-thigh legs in already-exported BVH files (option 3).

What it does for every frame:
  1. Sets the thigh and shin to the actor's correct lengths (from actor_sizes.csv,
     or --thigh/--shin, or a good reference BVH with --ref).
  2. Moves the feet down to the floor (old takes float).
  3. Uses 2-bone IK so each ankle lands where the original ankle was, keeping the
     original knee direction and the original foot rotation.
  4. Keeps the upper body exactly as recorded (only Hips height and leg joints change).

v2: each foot is lowered only as far as the surface under it (floor or box top),
so a toe resting on a box with the heel up no longer sinks into the box.

Originals are never changed. Output goes to --out as <name>_legfix_v2.bvh.

Examples (run inside the venv):
  python leg_fix_v2.py "G:\\...\\take_020_Actor_04.bvh" --out fixed
  python leg_fix_v2.py "G:\\...\\Actor_04" --recursive --out fixed
  python leg_fix_v2.py take.bvh --thigh 43.0 --shin 43.7 --out fixed
  python leg_fix_v2.py take.bvh --ref "C:\\...\\Actor_04_retest_01_004_Actor_04.bvh" --out fixed
"""
import argparse
import csv
import os
import re
import sys

import numpy as np

from bvh_lib import BVH, LEGS, foot_points, leg_lengths, longpath, rot_between

HERE = os.path.dirname(os.path.abspath(__file__))


def actor_id(path):
    m = re.search(r"Actor[ _]?0*(\d+)", os.path.basename(path), re.I)
    return int(m.group(1)) if m else None


def load_sizes(path):
    sizes = {}
    if not os.path.exists(path):
        return sizes
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            if not row.get("actor") or not row.get("thigh_cm"):
                continue
            sizes[int(re.sub(r"\D", "", row["actor"]))] = (float(row["thigh_cm"]), float(row["shin_cm"]))
    return sizes


def lowest_foot(bvh):
    pts = foot_points(bvh)
    return np.min(np.stack([p[:, 1] for p in pts.values()], axis=1), axis=1)


def smooth(a, n):
    """Centred moving average over n frames (per column), edges padded."""
    if n <= 1:
        return a
    k = np.ones(n) / n
    pad = np.pad(a, ((n // 2, n - 1 - n // 2), (0, 0)), mode="edge")
    return np.stack([np.convolve(pad[:, i], k, mode="valid") for i in range(a.shape[1])], axis=1)


BOX_CM = 41.0      # height of one box (measured: 40.4-41.9 cm across takes)
MAX_FLOAT_CM = 25  # a bigger "float" means the actor never stood on the floor, only on boxes


def estimate_float(b, floor_pct=2.0, floor_level=0.0):
    """How far the old feet float. If the lowest flat contact is way above the floor,
    the actor only stood on boxes: take whole box heights off."""
    f = float(np.percentile(lowest_foot(b), floor_pct)) - floor_level
    boxes = 0
    while f > MAX_FLOAT_CM:
        f -= BOX_CM
        boxes += 1
    return f, boxes


def foot_tracks(b):
    """Per foot: lowest point height, toe position, heel-up amount (ankle-toe height vs rest)."""
    fp = foot_points(b)
    out = {}
    for s in LEGS:
        _, _, foot, toe = LEGS[s]
        pts = [fp[foot], fp[toe]] + ([fp[toe + "_End"]] if toe + "_End" in fp else [])
        low = np.min(np.stack([p[:, 1] for p in pts], axis=1), axis=1)
        rest_rise = -b.offset[toe][1]
        heel_up = (fp[foot][:, 1] - fp[toe][:, 1]) - rest_rise
        out[s] = {"low": low, "toe": fp[toe], "heel_up": heel_up}
    return out


def planted(toe, fps, max_speed=15.0):
    v = np.zeros(len(toe))
    v[1:] = np.linalg.norm(np.diff(toe, axis=0), axis=1) * fps
    return v < max_speed


def detect_surfaces(b, float_cm, min_frames=30, gap_cm=3.0):
    """Surfaces the feet stand on: list of (height_cm, footprint_xz or None for floor).
    Found from frames where a foot is flat and still; height = that foot's lowest point - float."""
    fps = 1.0 / float(b.lines[b.frame_time_line].split()[-1])
    tr = foot_tracks(b)
    hs, xz = [], []
    for s in LEGS:
        t = tr[s]
        flat = (np.abs(t["heel_up"]) < 2.5) & planted(t["toe"], fps)
        hs.append(t["low"][flat])
        xz.append(t["toe"][flat][:, [0, 2]])
    hs, xz = np.concatenate(hs), np.concatenate(xz)
    surfaces = [(0.0, None)]
    if len(hs) == 0:
        return surfaces
    order = np.argsort(hs)
    hs, xz = hs[order], xz[order]
    groups, start = [], 0
    for i in range(1, len(hs) + 1):
        if i == len(hs) or hs[i] - hs[i - 1] > gap_cm:
            groups.append((start, i))
            start = i
    for a, z in groups:
        if z - a < min_frames:
            continue
        level = float(np.median(hs[a:z])) - float_cm
        if level < 5.0:
            continue
        pts = xz[a:z][:: max(1, (z - a) // 400)]
        surfaces.append((level, pts))
    return surfaces


def fill_gaps(on, max_gap):
    """Close short False gaps between True runs (stops on/off flicker)."""
    on = on.copy()
    idx = np.where(on)[0]
    for i, j in zip(idx[:-1], idx[1:]):
        if 1 < j - i <= max_gap:
            on[i:j] = True
    return on


def surface_under(surfaces, low, toe_xz, tol=3.0, reach_cm=25.0, max_gap=30):
    """Height of the highest surface under each frame's foot (not above the foot itself).
    tol: a foot resting up to 3 cm below the measured box top still counts as on the box.
    max_gap: brief 'off the box' blips shorter than 0.25 s are ignored."""
    S = np.zeros(len(low))
    for level, pts in surfaces[1:]:
        d = np.min(np.linalg.norm(toe_xz[:, None, :] - pts[None, :, :], axis=2), axis=1)
        on = fill_gaps((d < reach_cm) & (low >= level - tol), max_gap)
        S = np.where(on & (level > S), level, S)
    return S

def foot_drops(b, float_cm, surfaces, smooth_frames=15):
    """How far to lower each foot in each frame: the float, but never below the surface under it."""
    tr = foot_tracks(b)
    out = {}
    for s in LEGS:
        t = tr[s]
        S = surface_under(surfaces, t["low"], t["toe"][:, [0, 2]])
        limit = np.maximum(t["low"] - np.minimum(S, t["low"]), 0.0)
        d = np.minimum(float_cm, limit)
        d = smooth(d[:, None], smooth_frames)[:, 0]
        out[s] = np.clip(np.minimum(d, limit), 0.0, None)
    return out


def fix(src, dst, thigh, shin, floor_level, floor_pct, reach_pct, soft_start=0.97, smooth_frames=9):
    b = BVH(src)
    old_thigh, old_shin = leg_lengths(b)

    joints = []
    for s in LEGS:
        joints += list(LEGS[s][:3])
    pos, rot = b.world(joints)
    hips = b.parent[LEGS["Left"][0]]
    _, hrot = b.world([hips])
    R_hips = hrot[hips]

    # 1. how much the old take floats above the floor
    low = lowest_foot(b)
    float_cm, on_boxes = estimate_float(b, floor_pct, floor_level)

    # 2. per-foot, per-frame drop: lower by the float, but never below the surface
    #    (floor or box top) under that foot. Toe-on-box with heel up stays on the box.
    surfaces = detect_surfaces(b, float_cm)
    drops = foot_drops(b, float_cm, surfaces)
    targets = {s: pos[LEGS[s][2]] - drops[s][:, None] * [0, 1, 0] for s in LEGS}
    poles = {s: pos[LEGS[s][1]] - drops[s][:, None] * [0, 1, 0] for s in LEGS}
    reach = reach_pct / 100.0 * (thigh + shin)

    # 3. one constant hips height change so the new legs can reach the targets
    def need(delta):
        d = [np.linalg.norm(targets[s] - (pos[LEGS[s][0]] + [0, delta, 0]), axis=1) for s in LEGS]
        return float(np.percentile(np.maximum(d[0], d[1]), 99))

    lo, hi = -float_cm - 30.0, 30.0
    if need(lo) > reach:
        lo_ok = lo
    else:
        for _ in range(60):
            mid = (lo + hi) / 2
            if need(mid) <= reach:
                lo = mid
            else:
                hi = mid
        lo_ok = lo
    delta = lo_ok
    s0 = b.chan_start[b.root]
    yi = b.chan_names[b.root].index("Yposition")
    b.motion[:, s0 + yi] += delta

    clamped = 0
    for s in LEGS:
        up, knee_j, foot_j, _ = LEGS[s]
        H = pos[up] + [0, delta, 0]
        T = targets[s].copy()
        P = poles[s] + [0, delta, 0]
        v = T - H
        D = np.linalg.norm(v, axis=1)
        L = thigh + shin
        clamped += int(np.sum(D > L))
        # soft IK: near full stretch the leg eases out instead of snapping straight
        ds = soft_start * L
        soft = L - ds
        Dc = np.where(D > ds, ds + soft * (1 - np.exp(-(D - ds) / soft)), D)
        Dc = np.maximum(Dc, abs(thigh - shin) + 0.5)
        u = v / D[:, None]
        T = H + u * Dc[:, None]
        x = (thigh ** 2 - shin ** 2 + Dc ** 2) / (2 * Dc)
        h = np.sqrt(np.maximum(thigh ** 2 - x ** 2, 0.0))

        # knee direction: the original knee bend when the leg is clearly bent,
        # the foot's forward direction when the leg is nearly straight
        def perp(w):
            w = w - u * np.einsum("fi,fi->f", w, u)[:, None]
            return w / np.maximum(np.linalg.norm(w, axis=1), 1e-9)[:, None]
        oh, ok_, oa = pos[up], pos[knee_j], pos[foot_j]
        ou = (oa - oh) / np.linalg.norm(oa - oh, axis=1, keepdims=True)
        ob = (ok_ - oh) - ou * np.einsum("fi,fi->f", ok_ - oh, ou)[:, None]
        bend_cm = np.linalg.norm(ob, axis=1)
        fwd = np.einsum("fij,j->fi", rot[foot_j], np.array([0.0, 0.0, 1.0]))
        w = np.clip(bend_cm / 6.0, 0.0, 1.0)[:, None]
        n = w * perp(P - H) + (1 - w) * perp(fwd)
        n = perp(smooth(n, smooth_frames))
        K = H + u * x[:, None] + n * h[:, None]

        R_up_old, R_kn_old, R_ft_old = rot[up], rot[knee_j], rot[foot_j]
        d_th_old = np.einsum("fij,j->fi", R_up_old, b.offset[knee_j])
        R_up_new = rot_between(d_th_old, K - H) @ R_up_old
        # shin: start from the knee rotation the new thigh implies, then aim at the ankle
        R_kn_tmp = R_up_new @ np.swapaxes(R_up_old, 1, 2) @ R_kn_old
        d_sh_tmp = np.einsum("fij,j->fi", R_kn_tmp, b.offset[foot_j])
        R_kn_new = rot_between(d_sh_tmp, T - K) @ R_kn_tmp

        b.set_rot(up, np.swapaxes(R_hips, 1, 2) @ R_up_new)
        b.set_rot(knee_j, np.swapaxes(R_up_new, 1, 2) @ R_kn_new)
        b.set_rot(foot_j, np.swapaxes(R_kn_new, 1, 2) @ R_ft_old)

        ok = b.offset[knee_j] / np.linalg.norm(b.offset[knee_j])
        of = b.offset[foot_j] / np.linalg.norm(b.offset[foot_j])
        b.set_offset(knee_j, ok * thigh)
        b.set_offset(foot_j, of * shin)

    b.save(dst)
    return {
        "old_thigh": old_thigh, "old_shin": old_shin, "new_thigh": thigh, "new_shin": shin,
        "float_cm": float_cm, "hips_shift_cm": delta,
        "clamped_pct": 100.0 * clamped / (2 * b.motion.shape[0]),
        "lowest_on_box": on_boxes,
        "surfaces_cm": " ".join("%.1f" % s[0] for s in surfaces),
        "min_drop_cm": float(min(drops[s].min() for s in LEGS)),
    }


STOP = re.compile(r"^\d{1,2}-\d{1,2}-\d{4}$|half$|datasets$|^[A-Z]:\\?$", re.I)


def action_actor(path):
    """Action and actor from the source folders, e.g.
    ...\24-11-2026\2nd Half\Gaps (incl. jumps)\Step over\Small gap (0.3 m)\Actor_04\take.bvh
    -> ('Gaps (incl. jumps) - Step over - Small gap (0.3 m)', 'Actor_04').
    Folders above the action (date, 1st/2nd Half, dataset root) are ignored."""
    aid = actor_id(path)
    actor = f"Actor_{aid:02d}" if aid is not None else "Unknown_actor"
    parts = os.path.normpath(os.path.dirname(os.path.abspath(path))).split(os.sep)
    if parts and re.match(r"^Actor[ _]?\d+$", parts[-1], re.I):
        parts = parts[:-1]
    action = []
    for p in reversed(parts):
        if not p or STOP.search(p) or len(action) == 4:
            break
        if re.match(r"^Actor[ _]?\d+$", p, re.I):
            continue
        action.insert(0, p)
    name = " - ".join(action)
    if not name:
        stem = os.path.splitext(os.path.basename(path))[0]
        m = re.match(r"^(?:Batch_[A-Za-z0-9]+_)?(.+?)_\d+_Actor_?\d+$", stem, re.I)
        if m:
            name = m.group(1).replace("(_", "(").replace("_", " ")
    name = re.sub(r'[<>:"/\\|?*]', "", name).strip(" .")
    return name or "Unknown_action", actor

def collect(paths, recursive):
    out = []
    for p in paths:
        if os.path.isdir(p):
            for root, _, files in os.walk(p):
                out += [os.path.join(root, f) for f in sorted(files) if f.lower().endswith(".bvh")]
                if not recursive:
                    break
        elif p.lower().endswith(".bvh"):
            out.append(p)
    return out


def main():
    ap = argparse.ArgumentParser(description="Fix leg lengths in BVH files (never touches originals).")
    ap.add_argument("inputs", nargs="+", help="BVH files or folders")
    ap.add_argument("--out", required=True, help="output folder for fixed files")
    ap.add_argument("--recursive", action="store_true", help="look inside sub-folders too")
    ap.add_argument("--flat", action="store_true", help="put all files in --out directly (no action/actor folders)")
    ap.add_argument("--sizes", default=os.path.join(HERE, "actor_sizes.csv"))
    ap.add_argument("--thigh", type=float, help="correct thigh length cm (overrides sizes)")
    ap.add_argument("--shin", type=float, help="correct shin length cm (overrides sizes)")
    ap.add_argument("--ref", help="good reference BVH of the same actor; its leg lengths are used")
    ap.add_argument("--floor", type=float, default=0.0, help="height of the lowest foot point when standing (cm)")
    ap.add_argument("--floor-pct", type=float, default=2.0, help="percentile used to find the old floor")
    ap.add_argument("--reach", type=float, default=99.0, help="max leg stretch in %% of full length")
    a = ap.parse_args()

    files = collect(a.inputs, a.recursive)
    if not files:
        sys.exit("No .bvh files found.")
    os.makedirs(a.out, exist_ok=True)
    out_abs = os.path.abspath(a.out)
    sizes = load_sizes(a.sizes)
    ref_size = leg_lengths(BVH(a.ref)) if a.ref else None

    rows, done, skipped = [], 0, 0
    for i, src in enumerate(files, 1):
        name = os.path.basename(src)
        if os.path.abspath(os.path.dirname(src)) == out_abs:
            print(f"[{i}/{len(files)}] SKIP  {name} (already in output folder)")
            skipped += 1
            continue
        if a.thigh and a.shin:
            th, sh = a.thigh, a.shin
        elif ref_size:
            th, sh = ref_size
        else:
            aid = actor_id(src)
            if aid not in sizes:
                print(f"[{i}/{len(files)}] SKIP  {name} (no sizes for actor {aid} in {os.path.basename(a.sizes)})")
                skipped += 1
                continue
            th, sh = sizes[aid]
        stem = os.path.splitext(name)[0] + "_legfix_v2"
        folder = a.out if a.flat else os.path.join(a.out, *action_actor(src))
        os.makedirs(longpath(folder), exist_ok=True)
        dst = os.path.join(folder, stem + ".bvh")
        k = 2
        while os.path.exists(longpath(dst)):
            dst = os.path.join(folder, f"{stem}_{k}.bvh")
            k += 1
        try:
            r = fix(src, dst, th, sh, a.floor, a.floor_pct, a.reach)
        except Exception as e:
            print(f"[{i}/{len(files)}] ERROR {name}: {e}")
            skipped += 1
            continue
        done += 1
        print(f"[{i}/{len(files)}] FIXED {name}  thigh {r['old_thigh']:.1f}->{th:.1f}  shin {r['old_shin']:.1f}->{sh:.1f}"
              f"  float {r['float_cm']:.1f} cm  hips {r['hips_shift_cm']:+.1f} cm  over-stretch {r['clamped_pct']:.1f}%  surfaces {r['surfaces_cm']} cm")
        rows.append({"source": src, "output": dst, **{k2: (round(v, 2) if isinstance(v, float) else v) for k2, v in r.items()}})

    if rows:
        log = os.path.join(a.out, "leg_fix_v2_log.csv")
        new = not os.path.exists(log)
        with open(log, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            if new:
                w.writeheader()
            w.writerows(rows)
    print(f"\nSUMMARY: fixed {done} | skipped {skipped} | output folder: {out_abs}")


if __name__ == "__main__":
    main()
