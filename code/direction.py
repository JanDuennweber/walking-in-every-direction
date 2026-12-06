"""
Walking-direction estimation: data, conventional baseline and network.

Data (data/direction/<mode>/, written by generate_table3_data.sh LABELS=1):
TrainingData.txt and Labels.txt, line by line in lockstep. A scene is one
simulation iteration (28 frames, 0.25 s apart). Every foot instance carries
the walker it belongs to and the walker's yaw, which is its walking
direction (checked on the pilot data: the feet move along the yaw within
0.5 degrees on average).

Coordinates: directions are given as Unity yaw in degrees (0 = +z,
90 = +x). Grid coordinates are those of baselines.CENTROIDS (unit = one
square = 25 cm); fitted on the pilot data, grid_x = 4 x and
grid_y = 20 - 4 z (residual 0.37 units), so a grid displacement (dgx, dgy)
points in the direction yaw = atan2(dgx, -dgy).

Task: for a foot instance of a walker at frame t (the query), estimate the
walker's direction from the frames t-K+1 .. t.
  - conventional baseline: connected components per frame, nearest-
    neighbour linking backwards in time to earlier footfalls, direction =
    from the oldest linked footfall to the query
  - network: input = the K frames plus a mask channel of the query instance
    (K+1 channels, 20x40), output = (sin, cos) of the yaw
"""

import math
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn as nn

from archs.oriented_conv2d import OrientedConv2d
from baselines import CENTROIDS, H, W, cc_triangles

FRAMES_PER_SCENE = 28
K = 8   # frames per query window (2 s)


# ------------------------------------------------------------------ data
@dataclass
class Instance:
    mask: np.ndarray      # bool H x W
    walker: str
    tag: str              # Walker / StandingPerson
    foot: str
    yaw: float


@dataclass
class Scene:
    sid: str
    frames: np.ndarray                                  # uint8 T x H x W
    instances: list = field(default_factory=list)       # per frame: [Instance]


def _bits(s):
    return (np.frombuffer(s.encode(), dtype=np.uint8) - 48).astype(np.uint8)


def load_scenes(directory):
    data = open(f"{directory}/TrainingData.txt").read().splitlines()
    labels = open(f"{directory}/Labels.txt").read().splitlines()
    assert len(data) == len(labels), "TrainingData.txt and Labels.txt differ in length"
    scenes = {}
    for d, l in zip(data, labels):
        inp, out = d.split(":", 1)
        sid, frame, _, feet = l.split(";", 3)
        frame = int(frame)
        if frame >= FRAMES_PER_SCENE:
            continue
        sc = scenes.get(sid)
        if sc is None:
            sc = scenes[sid] = Scene(sid, np.zeros((FRAMES_PER_SCENE, H, W), np.uint8),
                                     [[] for _ in range(FRAMES_PER_SCENE)])
        sc.frames[frame] = _bits(inp[:H * W]).reshape(H, W)
        masks = [m for m in out.split(",") if m]
        feet = [f.split(",") for f in feet.split()]
        assert len(masks) == len(feet), f"scene {sid} frame {frame}: masks and labels differ"
        for m, f in zip(masks, feet):
            sc.instances[frame].append(Instance(_bits(m).reshape(H, W).astype(bool),
                                                f[0], f[1], f[2], float(f[7])))
    return list(scenes.values())


def split_scenes(scenes, test_fraction=0.15):
    """Deterministic split by scene order: the last scenes are the test set."""
    n_test = int(round(len(scenes) * test_fraction))
    return scenes[:len(scenes) - n_test], scenes[len(scenes) - n_test:]


@dataclass
class Query:
    scene: Scene
    t: int
    inst: Instance


def queries(scenes):
    return [Query(sc, t, inst) for sc in scenes for t in range(FRAMES_PER_SCENE)
            for inst in sc.instances[t] if inst.tag == "Walker"]


def angle_diff(a, b):
    """Signed difference a - b in degrees, in [-180, 180)."""
    return (np.asarray(a) - np.asarray(b) + 180.0) % 360.0 - 180.0


def grid_to_yaw(dgx, dgy):
    return math.degrees(math.atan2(dgx, -dgy)) % 360.0


# ------------------------------------------------------------- baseline
def baseline_direction(q, radius=4.0, min_step=1.0, k=K):
    """Conventional baseline. Starts at the query centroid and walks back
    through the frames: in each earlier frame, the connected component
    nearest to the oldest footfall found so far is linked if it lies within
    `radius` (grid units, 4 = 1 m); if it is also at least `min_step` away,
    it is a new, older footfall. Direction = oldest footfall -> query.
    Returns None when no earlier footfall is found."""
    head = CENTROIDS[q.inst.mask].mean(axis=0)
    oldest = head
    for s in range(q.t - 1, max(-1, q.t - k), -1):
        comp = cc_triangles(q.scene.frames[s], 2)
        ids = [i for i in np.unique(comp) if i != 0]
        if not ids:
            continue
        cents = np.array([CENTROIDS[comp == i].mean(axis=0) for i in ids])
        dist = np.linalg.norm(cents - oldest, axis=1)
        j = int(np.argmin(dist))
        if dist[j] <= radius and dist[j] >= min_step:
            oldest = cents[j]
    if np.allclose(oldest, head):
        return None
    d = head - oldest
    return grid_to_yaw(d[0], d[1])


# -------------------------------------------------------------- network
def network_input(q, k=K):
    x = np.zeros((k + 1, H, W), np.float32)
    for i in range(k):
        s = q.t - k + 1 + i
        if s >= 0:
            x[i] = q.scene.frames[s]
    x[k] = q.inst.mask
    return x


class DirectionNet(nn.Module):
    """Small fully convolutional network with dilated 3x3 convolutions
    (receptive field 33 cells), features averaged over the query instance,
    then a linear layer to (sin, cos). `oriented=True` replaces the first
    convolution by the bank of five oriented 1x3 kernels (OrientedConv2d)
    followed by a 1x1 convolution."""

    def __init__(self, k=K, width=16, oriented=False):
        super().__init__()
        c_in = k + 1
        if oriented:
            first = [OrientedConv2d(c_in), nn.Conv2d(5 * c_in, width, 1)]
        else:
            first = [nn.Conv2d(c_in, width, 3, padding=1)]
        layers = first + [nn.ReLU()]
        for dil in (1, 2, 4, 8):
            layers += [nn.Conv2d(width, width, 3, padding=dil, dilation=dil), nn.ReLU()]
        self.features = nn.Sequential(*layers)
        self.head = nn.Linear(width, 2)

    def forward(self, x):
        f = self.features(x)                              # B x C x H x W
        m = x[:, -1:]                                     # query mask
        pooled = (f * m).sum(dim=(2, 3)) / m.sum(dim=(2, 3)).clamp(min=1.0)
        out = self.head(pooled)
        return out / out.norm(dim=1, keepdim=True).clamp(min=1e-6)


def yaw_to_target(yaw):
    r = np.radians(yaw)
    return np.stack([np.sin(r), np.cos(r)], axis=-1).astype(np.float32)


def target_to_yaw(t):
    return np.degrees(np.arctan2(t[..., 0], t[..., 1])) % 360.0
