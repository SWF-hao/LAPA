#!/usr/bin/env python3
"""FourRoom geometry shared by the analysis scripts (224 x 224 world, walls at x = 112 and y = 112).
Doors (env.py DOOR_ORDER / DOOR_EDGES): top (112, 56) joins top_left - top_right, bottom (112, 168) joins
bottom_left - bottom_right, left (56, 112) joins top_left - bottom_left, right (168, 112) joins top_right - bottom_right.
closed_door_idx indexes DOOR_ORDER; -1 means that no door is closed.
A task is a 'detour' task when the closed door lies on the route that would be shortest with all doors open."""
import numpy as np

ORDER = ("top", "bottom", "left", "right")
DOOR = {"top": (112.0, 56.0), "bottom": (112.0, 168.0), "left": (56.0, 112.0), "right": (168.0, 112.0)}
DOOR_XY = np.array([DOOR[d] for d in ORDER])
EDGE = {"top": (0, 1), "bottom": (2, 3), "left": (0, 2), "right": (1, 3)}       # rooms: 0 TL, 1 TR, 2 BL, 3 BR
STRATA = ("open", "off-route", "detour")


def room(p):
    return int(p[0] > 112) + 2 * int(p[1] > 112)


def routes(a, b):
    """Door sequences of the simple paths between rooms a and b on the ring of four rooms."""
    if a == b:
        return [[]]
    out = []

    def visit(r, seen, doors):
        if r == b:
            out.append(doors)
            return
        for d, (u, v) in EDGE.items():
            if r in (u, v):
                n = v if r == u else u
                if n not in seen:
                    visit(n, seen | {n}, doors + [d])

    visit(a, {a}, [])
    return out


def length(s, g, doors):
    pts = [np.asarray(s, float)] + [np.asarray(DOOR[d], float) for d in doors] + [np.asarray(g, float)]
    return float(sum(np.linalg.norm(pts[i + 1] - pts[i]) for i in range(len(pts) - 1)))


def stratum(s, g, door_idx):
    """(stratum, shortest route length with all doors open, with the closed door) in px."""
    rs = routes(room(s), room(g))
    lo = min(length(s, g, r) for r in rs)
    if door_idx < 0:
        return "open", lo, lo
    lr = min(length(s, g, r) for r in rs if ORDER[door_idx] not in r)
    return ("detour" if lr > lo + 1.0 else "off-route"), lo, lr
