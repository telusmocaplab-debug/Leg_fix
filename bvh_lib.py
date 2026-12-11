"""Shared BVH helpers for mocap_lab (Motive BVH: Y up, centimetres, ZXY rotations)."""
import math
import os
import numpy as np


def longpath(p):
    """Let Windows read/write paths longer than 260 characters."""
    p = os.path.abspath(p)
    if os.name == "nt" and len(p) > 240 and not p.startswith("\\\\?\\"):
        return "\\\\?\\" + p
    return p

class BVH:
    def __init__(self, path):
        self.path = path
        self.lines = open(longpath(path), encoding="latin1").read().splitlines()
        self.parent, self.offset, self.offset_line = {}, {}, {}
        self.chan_start, self.chan_names, self.order = {}, {}, []
        stack, pend, col = [], None, 0
        for i, line in enumerate(self.lines):
            t = line.split()
            if not t:
                continue
            if t[0] == "MOTION":
                self.motion_line = i
                break
            if t[0] in ("ROOT", "JOINT"):
                pend = t[1]
            elif t[0] == "End":
                pend = stack[-1] + "_End"
            elif t[0] == "{":
                self.parent[pend] = stack[-1] if stack else None
                stack.append(pend)
                self.order.append(pend)
            elif t[0] == "}":
                stack.pop()
            elif t[0] == "OFFSET":
                self.offset[stack[-1]] = np.array([float(x) for x in t[1:4]])
                self.offset_line[stack[-1]] = i
            elif t[0] == "CHANNELS":
                n = int(t[1])
                self.chan_start[stack[-1]] = col
                self.chan_names[stack[-1]] = t[2:2 + n]
                col += n
        self.n_channels = col
        self.frame_time_line = self.motion_line + 2
        rows = [l.split() for l in self.lines[self.motion_line + 3:] if l.strip()]
        self.motion = np.array(rows, dtype=float)
        if self.motion.shape[1] != col:
            raise ValueError(f"{path}: motion has {self.motion.shape[1]} columns, header says {col}")
        self.root = self.order[0]

    def children(self, j):
        return [c for c, p in self.parent.items() if p == j]

    def local_rot(self, j, frames=None):
        """Local rotation matrices (F,3,3) for joint j."""
        m = self.motion if frames is None else self.motion[frames]
        F = m.shape[0]
        R = np.tile(np.eye(3), (F, 1, 1))
        if j not in self.chan_start:
            return R
        s = self.chan_start[j]
        for k, name in enumerate(self.chan_names[j]):
            if name.endswith("rotation"):
                R = R @ axis_rot(name[0], np.radians(m[:, s + k]))
        return R

    def root_pos(self):
        s = self.chan_start[self.root]
        names = self.chan_names[self.root]
        p = np.zeros((self.motion.shape[0], 3))
        for k, name in enumerate(names):
            if name.endswith("position"):
                p[:, "XYZ".index(name[0])] = self.motion[:, s + k]
        return p + self.offset[self.root]

    def chain(self, j):
        c = []
        while j is not None:
            c.append(j)
            j = self.parent[j]
        return c[::-1]

    def world(self, joints):
        """World positions and rotations for the given joints (and their ancestors)."""
        need = []
        for j in joints:
            for a in self.chain(j):
                if a not in need:
                    need.append(a)
        pos, rot = {}, {}
        for j in need:
            p = self.parent[j]
            L = self.local_rot(j)
            if p is None:
                pos[j] = self.root_pos()
                rot[j] = L
            else:
                pos[j] = pos[p] + np.einsum("fij,j->fi", rot[p], self.offset[j])
                rot[j] = rot[p] @ L
        return pos, rot

    def set_offset(self, j, vec):
        self.offset[j] = np.array(vec, dtype=float)
        i = self.offset_line[j]
        indent = self.lines[i][: len(self.lines[i]) - len(self.lines[i].lstrip())]
        self.lines[i] = indent + "OFFSET %.6f %.6f %.6f" % tuple(vec)

    def set_rot(self, j, R):
        """Write local rotation matrices (F,3,3) back into j's channels (Z X Y order only)."""
        names = [n for n in self.chan_names[j] if n.endswith("rotation")]
        if [n[0] for n in names] != ["Z", "X", "Y"]:
            raise ValueError(f"{j}: only ZXY rotation order is supported, got {names}")
        z, x, y = euler_zxy(R)
        s = self.chan_start[j]
        for k, name in enumerate(self.chan_names[j]):
            if name == "Zrotation":
                self.motion[:, s + k] = z
            elif name == "Xrotation":
                self.motion[:, s + k] = x
            elif name == "Yrotation":
                self.motion[:, s + k] = y

    def save(self, path):
        head = self.lines[: self.motion_line + 3]
        with open(longpath(path), "w", encoding="latin1", newline="\n") as f:
            f.write("\n".join(head) + "\n")
            for row in self.motion:
                f.write(" ".join("%.6f" % v for v in row) + "\n")


def axis_rot(axis, a):
    c, s = np.cos(a), np.sin(a)
    F = a.shape[0]
    R = np.zeros((F, 3, 3))
    if axis == "X":
        R[:, 0, 0] = 1; R[:, 1, 1] = c; R[:, 1, 2] = -s; R[:, 2, 1] = s; R[:, 2, 2] = c
    elif axis == "Y":
        R[:, 1, 1] = 1; R[:, 0, 0] = c; R[:, 0, 2] = s; R[:, 2, 0] = -s; R[:, 2, 2] = c
    else:
        R[:, 2, 2] = 1; R[:, 0, 0] = c; R[:, 0, 1] = -s; R[:, 1, 0] = s; R[:, 1, 1] = c
    return R


def euler_zxy(R):
    """Inverse of R = Rz @ Rx @ Ry. Returns degrees (z, x, y)."""
    x = np.arcsin(np.clip(R[:, 2, 1], -1.0, 1.0))
    z = np.arctan2(-R[:, 0, 1], R[:, 1, 1])
    y = np.arctan2(-R[:, 2, 0], R[:, 2, 2])
    return np.degrees(z), np.degrees(x), np.degrees(y)


def rot_between(a, b):
    """Per-frame minimal rotation taking unit vectors a -> b. a,b: (F,3)."""
    a = a / np.linalg.norm(a, axis=1, keepdims=True)
    b = b / np.linalg.norm(b, axis=1, keepdims=True)
    v = np.cross(a, b)
    c = np.einsum("fi,fi->f", a, b)
    F = a.shape[0]
    K = np.zeros((F, 3, 3))
    K[:, 0, 1] = -v[:, 2]; K[:, 0, 2] = v[:, 1]
    K[:, 1, 0] = v[:, 2]; K[:, 1, 2] = -v[:, 0]
    K[:, 2, 0] = -v[:, 1]; K[:, 2, 1] = v[:, 0]
    k = 1.0 / np.maximum(1.0 + c, 1e-9)
    return np.eye(3)[None] + K + (K @ K) * k[:, None, None]


LEGS = {
    "Left": ("LeftUpLeg", "LeftLeg", "LeftFoot", "LeftToeBase"),
    "Right": ("RightUpLeg", "RightLeg", "RightFoot", "RightToeBase"),
}


def leg_lengths(bvh):
    """(thigh_cm, shin_cm) averaged over both legs, from the skeleton header."""
    th = np.mean([np.linalg.norm(bvh.offset[LEGS[s][1]]) for s in LEGS])
    sh = np.mean([np.linalg.norm(bvh.offset[LEGS[s][2]]) for s in LEGS])
    return float(th), float(sh)


def foot_points(bvh):
    """World positions of ankle, toe base and toe end for both feet."""
    joints = []
    for s in LEGS:
        _, _, foot, toe = LEGS[s]
        joints += [foot, toe]
        if toe + "_End" in bvh.offset:
            joints.append(toe + "_End")
    pos, rot = bvh.world([j for j in joints if not j.endswith("_End")])
    for s in LEGS:
        toe = LEGS[s][3]
        if toe + "_End" in bvh.offset:
            pos[toe + "_End"] = pos[toe] + np.einsum("fij,j->fi", rot[toe], bvh.offset[toe + "_End"])
    return pos
