#!/usr/bin/env python3
"""
merry_chrismas.py — 3D ASCII Christmas Tree Video Engine (60 fps) · nerd.dev

Generates:
  1. Tree-only 60 fps video (1080x1296): merry_chrismas_60fps.mp4
  2. Split-screen 60 fps 9:16 video (1080x1920): merry_chrismas_code_60fps.mp4
     featuring the live character-by-character typing code pane with block
     cursor, top-edge fade, and nerd.dev header synchronized to every phase
     of our own merry_chrismas.py execution.
"""

import argparse
import io
import keyword
import os
import subprocess
import textwrap
import time
import tokenize
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import cv2

TAU = 2.0 * np.pi

# Scene geometry & timeline (seconds)
GROUND, Y0, Y1 = -1.24, -0.95, 1.55
DURATION, FPS = 20.0, 60
T_GROUND = (0.08, 0.78)
T_GROW = (1.00, 6.00)
T_GARLAND = (6.30, 8.35)
T_BALLS = (7.55, 9.65)
T_LIGHTS = (8.15, 11.40)
T_GIFTS = (9.55, 11.50)
T_STAR = 11.65
T_MSG = 13.00

MESSAGE = "M E R R Y   C H R I S T M A S   2 0 2 6"
BRAND = "nerd.dev"
SCRIPT_NAME = "merry_chrismas.py"

# Canvas dimensions (90x72 ASCII grid -> 1080x1296 top; 1080x1920 9:16 split)
COLS, ROWS = 90, 72
CW, CH, FONT_PX, HUD_PX = 12, 18, 18, 20
W, H = COLS * CW, ROWS * CH  # 1080 x 1296
SPLIT_H = 1920
CODE_PANEL_H = SPLIT_H - H   # 624 px

# Palette (linear 0..1 RGB)
BG_RGB = np.array([2, 4, 10], dtype=np.float32)
WHITE = np.array([0.98, 0.99, 1.00], dtype=np.float32)
GOLD = np.array([1.00, 0.85, 0.28], dtype=np.float32)
BAUBLE_GOLD = np.array([1.00, 0.78, 0.24], dtype=np.float32)
RED = np.array([0.98, 0.20, 0.22], dtype=np.float32)
GREEN_BOX = np.array([0.22, 0.86, 0.34], dtype=np.float32)
BLUE_BOX = np.array([0.30, 0.50, 0.98], dtype=np.float32)
WARM = np.array([1.00, 0.88, 0.48], dtype=np.float32)
GROUND_COL = np.array([0.52, 0.58, 0.74], dtype=np.float32)

# HUD & minimalist terminal theme (0..255 RGB)
DIM = (112, 120, 140)
ACCENT = (255, 196, 90)
SIGN_COL = (182, 178, 204)

TERM_BG = (3, 3, 5)
BRAND_COL = (232, 232, 236)
FILE_TAG_COL = (104, 108, 120)
GUTTER_COL = (78, 80, 88)
CURSOR_COL = (242, 244, 248)
TOK_DEFAULT = (212, 214, 220)
TOK_KEYWORD = (216, 114, 124)
TOK_FUNC = (134, 172, 228)
TOK_BUILTIN = (180, 198, 222)
TOK_COMMENT = (104, 108, 118)

# Material IDs & ASCII luminance ramps
NEEDLE, SNOW, TRUNK, TINSEL, BALL, LIGHT, GIFT = range(7)
RAMPS = {
    NEEDLE: np.array([ord(c) for c in ".,:;~-^vx+*X&%W#"], dtype=np.uint8),
    SNOW:   np.array([ord(c) for c in ".:+*#"], dtype=np.uint8),
    TRUNK:  np.array([ord(c) for c in ".:-=+*#%#"], dtype=np.uint8),
    TINSEL: np.array([ord(c) for c in ".-~=*#@"], dtype=np.uint8),
    BALL:   np.array([ord(c) for c in ".:-+oO0#@"], dtype=np.uint8),
    LIGHT:  np.array([ord(c) for c in "+*o#@"], dtype=np.uint8),
    GIFT:   np.array([ord(c) for c in ".:-+=xX%%##@"], dtype=np.uint8),
}
BUILTINS = {
    "int", "float", "str", "len", "range", "enumerate", "zip",
    "min", "max", "abs", "round", "sum", "ord", "chr", "np",
}


def smooth(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-8)


def fib_sphere(n):
    i = np.arange(n, dtype=np.float64)
    y = 1.0 - (i / max(n - 1, 1)) * 2.0
    r = np.sqrt(np.maximum(0.0, 1.0 - y * y))
    theta = np.pi * (3.0 - np.sqrt(5.0)) * i
    return np.stack([np.cos(theta) * r, y, np.sin(theta) * r], axis=1)


def envelope(y):
    u = np.clip((y - Y0) / (Y1 - Y0), 0.0, 1.0)
    return 1.06 * ((1.0 - u) ** 0.92) + 0.03 * np.sin(u * np.pi * 6.0) * (1.0 - u)


def grow_time(y):
    frac = np.clip((y - GROUND) / (Y1 - GROUND), 0.0, 1.0)
    return T_GROW[0] + (T_GROW[1] - T_GROW[0]) * frac


class ParticleCloud:
    def __init__(self):
        self._p, self._n, self._c = [], [], []
        self._mat, self._t0, self._base = [], [], []
        self._centre, self._pop, self._phase = [], [], []

    def add(self, p, n, col, mat, t0, base=1.0, centre=None, pop=False, phase=0.0):
        p = np.asarray(p, dtype=np.float32)
        m = len(p)
        n = np.asarray(n, dtype=np.float32)
        if n.ndim == 1:
            n = np.broadcast_to(n, (m, 3)).copy()
        col = np.asarray(col, dtype=np.float32)
        if col.ndim == 1:
            col = np.broadcast_to(col, (m, 3)).copy()
        centre = p.copy() if centre is None else np.broadcast_to(
            np.asarray(centre, dtype=np.float32), (m, 3)).copy()
        self._p.append(p)
        self._n.append(unit(n))
        self._c.append(col)
        self._mat.append(np.broadcast_to(np.asarray(mat, dtype=np.uint8), (m,)).copy())
        self._t0.append(np.broadcast_to(np.asarray(t0, dtype=np.float32), (m,)).copy())
        self._base.append(np.broadcast_to(np.asarray(base, dtype=np.float32), (m,)).copy())
        self._centre.append(centre)
        self._pop.append(np.full(m, pop, dtype=bool))
        self._phase.append(np.broadcast_to(np.asarray(phase, dtype=np.float32), (m,)).copy())

    def pack(self):
        return {
            "p": np.concatenate(self._p), "n": np.concatenate(self._n),
            "c": np.concatenate(self._c), "mat": np.concatenate(self._mat),
            "t0": np.concatenate(self._t0), "base": np.concatenate(self._base),
            "centre": np.concatenate(self._centre), "pop": np.concatenate(self._pop),
            "phase": np.concatenate(self._phase),
        }


def build_tree():
    rng = np.random.default_rng(7)
    cloud = ParticleCloud()
    tips = []

    # 1. Whorls of drooping pine branches with snow-dusted tips
    for i, y in enumerate(np.linspace(Y0 + 0.02, Y1 - 0.06, 24)):
        u = (y - Y0) / (Y1 - Y0)
        R = envelope(y) + 0.05
        nb = int(6 + 12 * (1.0 - u))
        for b in range(nb):
            a = TAU * (b + 0.5 * rng.random()) / nb + i * 0.77
            L = R * rng.uniform(0.85, 1.08)
            n = int(25 + 270 * L)
            s = rng.random(n) ** 0.65
            d = np.array([np.cos(a), 0.0, np.sin(a)])
            side = np.array([-np.sin(a), 0.0, np.cos(a)])
            spread = (0.025 + 0.09 * s) * rng.normal(0, 1, n)
            sl = s * L
            p = d * sl[:, None] + side * spread[:, None]
            p[:, 1] = y + 0.06 * sl - 0.20 * sl ** 2 + 0.012 * rng.normal(0, 1, n)
            nrm = unit(d * 0.75 + [0.0, 0.55, 0.0] + 0.3 * rng.normal(0, 1, (n, 3)))
            ao = (0.30 + 0.70 * s ** 1.3) * rng.uniform(0.75, 1.1, n)
            snow = (s > 0.5) & (rng.random(n) < 0.06 * s) & (nrm[:, 1] > 0.5)
            green = [0.10, 0.48, 0.18] + np.array([0.12, 0.38, 0.14]) * rng.random((n, 1))
            cloud.add(p, nrm, np.where(snow[:, None], WHITE, green),
                      np.where(snow, SNOW, NEEDLE), grow_time(y) + 0.45 * s,
                      base=np.where(snow, 1.0, ao))
            tl = 0.93 * L
            tips.append(d * tl + [0.0, y + 0.06 * tl - 0.20 * tl ** 2, 0.0])

    # 2. Inner pine core & textured bark trunk
    m = 9500
    y = Y0 + (Y1 - 0.08 - Y0) * rng.random(m)
    phi = rng.random(m) * TAU
    out = np.stack([np.cos(phi), np.full(m, 0.3), np.sin(phi)], 1)
    r = 0.68 * envelope(y)
    cloud.add(np.stack([np.cos(phi) * r, y, np.sin(phi) * r], 1), out,
              (0.10, 0.44, 0.17), NEEDLE, grow_time(y), base=0.72)

    m = 1500
    y, phi = GROUND + rng.random(m) * (Y0 + 0.1 - GROUND), rng.random(m) * TAU
    n = np.stack([np.cos(phi), np.zeros(m), np.sin(phi)], 1)
    bark = 0.75 + 0.25 * np.sign(np.sin(phi * 30 + y * 5))
    cloud.add(n * 0.08 + np.stack([np.zeros(m), y, np.zeros(m)], 1), n,
              np.array([0.42, 0.26, 0.14]) * bark[:, None], TRUNK, grow_time(y))

    # 3. Gold tinsel garland spiraling upward in swags
    u = np.linspace(0.0, 1.0, 2600)
    yg = Y0 + 0.15 + (Y1 - Y0 - 0.45) * u
    ag = TAU * 3.6 * u + 0.9
    swag = -0.07 * np.abs(np.sin(ag * 2.5))
    rg = envelope(yg) + 0.08
    line = np.stack([np.cos(ag) * rg, yg + swag, np.sin(ag) * rg], 1)
    for _ in range(4):
        nrm = np.stack([np.cos(ag), np.full_like(u, 0.3), np.sin(ag)], 1)
        nrm += 0.6 * rng.normal(0, 1, line.shape)
        t_gar = T_GARLAND[0] + u * (T_GARLAND[1] - T_GARLAND[0])
        cloud.add(line + 0.016 * rng.normal(0, 1, line.shape), nrm,
                  GOLD, TINSEL, t_gar, phase=rng.random(len(line)) * TAU)

    # 4. Glossy red & gold baubles along a golden-angle spiral
    sphere = fib_sphere(160)
    for k in range(34):
        u = (k + rng.random()) / 34.0
        y = Y0 + 0.08 + u * (Y1 - Y0 - 0.38)
        a = k * 2.39996 + rng.random() * 0.4
        c = np.array([np.cos(a), 0.0, np.sin(a)]) * envelope(y) + [0.0, y - 0.03, 0.0]
        rad = 0.058 + 0.032 * (1.0 - u)
        col = RED if k % 2 == 0 else BAUBLE_GOLD
        t_ball = T_BALLS[0] + rng.random() * (T_BALLS[1] - T_BALLS[0])
        cloud.add(c + sphere * rad, sphere, col, BALL, t_ball, centre=c, pop=True)

    # 5. 170 twinkling warm fairy lights on branch tips
    tips = np.array(tips)
    pick = rng.choice(len(tips), min(170, len(tips)), replace=False)
    bulb = fib_sphere(16)
    light_t0 = T_LIGHTS[0] + rng.random(len(pick)) * (T_LIGHTS[1] - T_LIGHTS[0])
    for c, t0 in zip(tips[pick], light_t0):
        col = WARM if rng.random() < 0.8 else np.array([1.0, 0.95, 0.85], dtype=np.float32)
        cloud.add(c + bulb * 0.032, bulb, col, LIGHT, t0,
                  centre=c, phase=rng.random() * TAU)

    # 6. Six wrapped presents with crossed ribbons and 2-loop bows
    gifts = [
        (0.3, 1.12, 0.30, 0.24, 0.28, 0.4, RED, GOLD),
        (1.5, 1.18, 0.26, 0.30, 0.26, 0.8, BLUE_BOX, GOLD),
        (2.6, 1.10, 0.34, 0.18, 0.26, 1.0, GOLD, RED),
        (3.7, 1.18, 0.24, 0.26, 0.24, 0.5, WHITE, RED),
        (4.7, 1.12, 0.30, 0.22, 0.30, 0.1, GREEN_BOX, RED),
        (5.6, 1.22, 0.22, 0.26, 0.22, 0.6, RED, WHITE),
    ]
    loop = fib_sphere(80)
    for g, (a, dist, w, h, d, rot, body, rib) in enumerate(gifts):
        areas = np.array([w * d, h * d, h * d, h * w, h * w])
        m = int(5000 * areas.sum())
        face = rng.choice(5, m, p=areas / areas.sum())
        fa, fb = rng.random(m) - 0.5, rng.random(m) - 0.5
        lx = np.select([face == 0, face == 1, face == 2],
                       [fa * w, np.full(m, w / 2), np.full(m, -w / 2)], fa * w)
        ly = np.where(face == 0, h, (fb + 0.5) * h)
        lz = np.select([face == 0, face <= 2, face == 3],
                       [fb * d, fa * d, np.full(m, d / 2)], np.full(m, -d / 2))
        n = np.array([[0, 1, 0], [1, 0, 0], [-1, 0, 0], [0, 0, 1], [0, 0, -1.0]])[face]
        on_x, on_z = np.abs(lx) < 0.022, np.abs(lz) < 0.022
        ribbon = np.select([face == 0, face <= 2], [on_x | on_z, on_z], on_x)
        bow = np.concatenate([loop * [0.05, 0.03, 0.025] + [sx * 0.045, h + 0.025, 0.0]
                              for sx in (-1, 1)], axis=0)
        local_p = np.concatenate([np.stack([lx, ly, lz], 1), bow], axis=0)
        local_n = np.concatenate([n, loop, loop], axis=0)
        cols_g = np.where(np.concatenate([ribbon, np.ones(len(bow), dtype=bool)])[:, None],
                          rib, body)
        cr, sr = np.cos(rot), np.sin(rot)
        px = local_p[:, 0] * cr - local_p[:, 2] * sr + np.cos(a) * dist
        pz = local_p[:, 0] * sr + local_p[:, 2] * cr + np.sin(a) * dist
        py = local_p[:, 1] + GROUND
        nx = local_n[:, 0] * cr - local_n[:, 2] * sr
        nz = local_n[:, 0] * sr + local_n[:, 2] * cr
        centre = np.array([np.cos(a) * dist, GROUND + h * 0.5, np.sin(a) * dist], dtype=np.float32)
        t_gift = T_GIFTS[0] + (g / max(len(gifts) - 1, 1)) * (T_GIFTS[1] - T_GIFTS[0])
        cloud.add(np.stack([px, py, pz], 1), np.stack([nx, local_n[:, 1], nz], 1),
                  cols_g, GIFT, t_gift, centre=centre, pop=True)

    return cloud.pack(), light_t0


def project(pts, cols, rows, aspect):
    cam_y, cam_z, fov = 0.15, 7.0, 114.0
    dz = cam_z - pts[:, 2]
    inv = fov / np.maximum(dz, 0.25)
    sx = cols * 0.5 + pts[:, 0] * inv * aspect
    sy = 35.0 - (pts[:, 1] - cam_y) * inv
    return sx, sy, dz


def point_in_poly(px, py, poly):
    res = np.zeros_like(px, dtype=bool)
    for i in range(len(poly)):
        (x1, y1), (x2, y2) = poly[i], poly[(i + 1) % len(poly)]
        res ^= ((y1 > py) != (y2 > py)) & (px < (x2 - x1) * (py - y1) / (y2 - y1 + 1e-9) + x1)
    return res


def put(char, col, y, x, ch, tint, power):
    if 0 <= y < char.shape[0] and 0 <= x < char.shape[1]:
        char[y, x] = ord(ch) if isinstance(ch, str) else ch
        col[y, x] = np.clip(np.asarray(tint, dtype=np.float32) * float(power), 0.0, 1.45)


def draw_star(char, col, cx, cy, size, t, power, aspect, flash=0.0):
    tint = GOLD + (1.0 - GOLD) * flash
    power = power * (1.0 + 1.6 * flash)
    for k in range(8):
        ang = k * TAU / 8.0 + 0.10 * np.sin(t * 0.7)
        if np.sin(ang) < -0.3:
            continue
        reach = size * (3.4 + 0.8 * np.sin(t * 3.0 + k * 1.3)) * (1.0 if k % 2 == 0 else 0.80)
        ch = "-|/\\"[[0, 2, 1, 3][int(round((np.degrees(ang) % 180.0) / 45.0)) % 4]]
        for s in np.arange(size * 1.05, reach, 0.5):
            y, x = int(round(cy - np.sin(ang) * s)), int(round(cx + np.cos(ang) * s * aspect))
            if 0 <= y < char.shape[0] and 0 <= x < char.shape[1] and col[y, x].max() < 0.45:
                put(char, col, y, x, ch, tint, power * 0.78 * (1.0 - 0.85 * s / reach))

    poly, hx = [], aspect * 1.18
    for k in range(10):
        ang = np.pi / 2.0 + k * TAU / 10.0 + 0.03 * np.sin(t * 1.2)
        r = size * (1.0 if k % 2 == 0 else 0.46)
        poly.append((cx + np.cos(ang) * r * hx, cy - np.sin(ang) * r))

    r_pad = int(np.ceil(size * hx)) + 2
    y_min, y_max = max(0, cy - int(np.ceil(size)) - 2), min(char.shape[0], cy + int(np.ceil(size)) + 3)
    x_min, x_max = max(0, cx - r_pad), min(char.shape[1], cx + r_pad + 1)
    yy, xx = np.mgrid[y_min:y_max, x_min:x_max]
    inside = point_in_poly(xx.astype(np.float32), yy.astype(np.float32), poly)
    dist = np.sqrt(((xx - cx) / hx) ** 2 + (yy - cy) ** 2) / max(size, 1e-5)
    for y, x, d in zip(yy[inside], xx[inside], dist[inside]):
        ch, pwr = ("@", power * 1.25) if d < 0.48 else (("#", power * 1.08) if d < 0.78 else ("*", power * 0.92))
        put(char, col, int(y), int(x), ch, tint, pwr)


class SnowSystem:
    def __init__(self, cols, rows, count=460):
        rng = np.random.default_rng(42)
        self.cols, self.rows = cols, rows
        self.x0, self.y0 = rng.uniform(0, cols, count), rng.uniform(0, rows, count)
        self.speed = rng.uniform(1.6, 5.8, count)
        self.sway_amp = rng.uniform(0.5, 2.2, count)
        self.sway_freq = rng.uniform(0.4, 1.3, count)
        self.phase = rng.uniform(0, TAU, count)
        depth = rng.random(count)
        self.chars = np.where(depth > 0.68, ord("+"), np.where(depth > 0.28, ord("."), ord("*")))
        self.bright = np.where(depth > 0.68, 0.95, np.where(depth > 0.28, 0.52, 0.82))

    def draw(self, char, col, t):
        ys = ((self.y0 + self.speed * t) % self.rows).astype(int)
        xs = ((self.x0 + self.sway_amp * np.sin(t * self.sway_freq + self.phase) + 0.45 * t) % self.cols).astype(int)
        for y, x, ch, br in zip(ys, xs, self.chars, self.bright):
            if char[y, x] == 0 or col[y, x].max() < 0.35:
                char[y, x] = ch
                col[y, x] = WHITE * (br * (0.85 + 0.15 * np.sin(t * 3.0 + x)))


def draw_ground(char, col, rows, cols, t, rot):
    horizon = int(round(rows * 0.528))
    fade = float(smooth((t - T_GROUND[0]) / (T_GROUND[1] - T_GROUND[0])))
    yy, xx = np.mgrid[horizon:rows, 0:cols]
    dy = np.maximum((yy - horizon + 0.6) / (rows - horizon), 0.015)
    z_world = 1.65 / dy
    x_world = ((xx - cols * 0.5) / (cols * 0.5)) * z_world * 1.45
    cr, sr = np.cos(-rot), np.sin(-rot)
    gx, gz = x_world * cr - z_world * sr, x_world * sr + z_world * cr
    pat = np.sin(gx * 2.4) * np.cos(gz * 2.4) + 0.45 * np.sin(gx * 5.7 + gz * 3.3)
    is_dash = (pat > 0.28) & (dy > 0.14)
    atten = np.clip(0.24 + 0.72 * (dy ** 0.52), 0.0, 1.0) * (0.72 + 0.28 * np.clip(pat, -1, 1))
    char[horizon:rows, :] = np.where(is_dash, ord("-"), ord(".")).astype(np.uint8)
    col[horizon:rows, :] = GROUND_COL[None, None, :] * (atten[:, :, None] * fade * 0.98)


def render_frame_grid(scene, light_t0, snow_sys, t, cols=COLS, rows=ROWS, aspect=CH / CW):
    char = np.zeros((rows, cols), dtype=np.uint8)
    col = np.zeros((rows, cols, 3), dtype=np.float32)
    rot = 0.31 * t

    draw_ground(char, col, rows, cols, t, rot)
    snow_sys.draw(char, col, t)

    t0 = scene["t0"]
    alive = t >= t0
    if np.any(alive):
        p = scene["p"][alive].copy()
        n = scene["n"][alive]
        c = scene["c"][alive].copy()
        mat = scene["mat"][alive]
        age = t - t0[alive]
        base = scene["base"][alive]
        pop = scene["pop"][alive]
        phase = scene["phase"][alive]

        if np.any(pop):
            centre = scene["centre"][alive][pop]
            s_pop = smooth(age[pop] / 0.28)
            s_pop = s_pop + 0.14 * np.sin(s_pop * np.pi) * (1.0 - s_pop)
            p[pop] = centre + (p[pop] - centre) * s_pop[:, None]

        cr, sr = np.cos(rot), np.sin(rot)
        pr = np.stack([p[:, 0] * cr + p[:, 2] * sr, p[:, 1], -p[:, 0] * sr + p[:, 2] * cr], 1)
        nr = np.stack([n[:, 0] * cr + n[:, 2] * sr, n[:, 1], -n[:, 0] * sr + n[:, 2] * cr], 1)

        sx, sy, depth = project(pr, cols, rows, aspect)
        ix, iy = np.rint(sx).astype(np.int32), np.rint(sy).astype(np.int32)
        inb = (ix >= 0) & (ix < cols) & (iy >= 0) & (iy < rows) & (depth > 0.3)

        if np.any(inb):
            ix, iy, depth = ix[inb], iy[inb], depth[inb]
            nr, c, mat, age, base, phase = nr[inb], c[inb], mat[inb], age[inb], base[inb], phase[inb]

            L_key = unit(np.array([0.42, 0.55, 0.72], dtype=np.float32))
            L_fill = unit(np.array([-0.55, 0.25, 0.65], dtype=np.float32))
            H_vec = unit(L_key + unit(np.array([0.0, 0.08, 1.0], dtype=np.float32)))

            ndotl = np.maximum(0.0, np.sum(nr * L_key, axis=1))
            ndotf = np.maximum(0.0, np.sum(nr * L_fill, axis=1))
            ndoth = np.maximum(0.0, np.sum(nr * H_vec, axis=1))

            lum = (0.34 + 0.62 * ndotl + 0.24 * ndotf) * base
            col_gain = (0.68 + 0.52 * ndotl + 0.22 * ndotf) * (0.45 + 0.55 * base)

            is_ball = mat == BALL
            if np.any(is_ball):
                spec = (ndoth[is_ball] ** 12) * 0.95
                lum[is_ball] = 0.35 + 0.68 * ndotl[is_ball] + spec
                col_gain[is_ball] = 0.75 + 0.55 * ndotl[is_ball] + spec * 0.6
                c[is_ball] = np.clip(c[is_ball] + spec[:, None] * 0.75, 0.0, 1.0)

            is_tinsel = mat == TINSEL
            if np.any(is_tinsel):
                sparkle = 0.65 + 0.55 * np.sin(t * 7.5 + phase[is_tinsel])
                lum[is_tinsel] = (0.55 + 0.55 * ndotl[is_tinsel]) * sparkle
                col_gain[is_tinsel] = (0.85 + 0.45 * ndotl[is_tinsel]) * sparkle

            is_light = mat == LIGHT
            if np.any(is_light):
                twinkle = 0.72 + 0.55 * np.sin(t * 6.5 + phase[is_light])
                lum[is_light] = 0.92 * twinkle
                col_gain[is_light] = 1.15 * twinkle

            is_snow = mat == SNOW
            if np.any(is_snow):
                lum[is_snow] = 0.78 + 0.30 * ndotl[is_snow]
                col_gain[is_snow] = 0.92 + 0.25 * ndotl[is_snow]

            is_gift = mat == GIFT
            if np.any(is_gift):
                lum[is_gift] = 0.48 + 0.62 * ndotl[is_gift] + 0.18 * ndotf[is_gift]
                col_gain[is_gift] = 0.82 + 0.48 * ndotl[is_gift] + 0.15 * ndotf[is_gift]

            flash_dur = np.where(mat == LIGHT, 0.25, np.where(mat == GIFT, 0.42, 0.38))
            birth_flash = np.clip(1.0 - age / flash_dur, 0.0, 1.0) ** 1.8
            c = c * (1.0 - birth_flash[:, None]) + WHITE[None, :] * birth_flash[:, None]
            lum = lum + birth_flash * 1.05
            col_gain = col_gain + birth_flash * 0.75

            ch_out = np.empty(len(lum), dtype=np.uint8)
            lum_clamped = np.clip(lum, 0.0, 1.0)
            for m_id, ramp in RAMPS.items():
                mask = mat == m_id
                if np.any(mask):
                    idx = np.clip((lum_clamped[mask] * (len(ramp) - 1)).astype(np.int32), 0, len(ramp) - 1)
                    ch_out[mask] = ramp[idx]

            depth_fade = np.clip(1.16 - 0.055 * (depth - 5.5), 0.62, 1.18)
            rgb_out = np.clip(c * (col_gain[:, None] * depth_fade[:, None]), 0.0, 1.38)

            z_sort = depth - np.where(is_light, 0.12, np.where(is_ball, 0.06, np.where(is_tinsel, 0.05, 0.0)))
            order = np.argsort(-z_sort)
            flat_idx = iy[order] * cols + ix[order]
            char.ravel()[flat_idx] = ch_out[order]
            col.reshape(-1, 3)[flat_idx] = rgb_out[order]

    # Star burst on top of the tree
    if t >= T_STAR:
        on = float(smooth((t - T_STAR) / 0.30))
        flash = float(np.clip(1.0 - (t - T_STAR) / 1.0, 0.0, 1.0) ** 2)
        tx, ty, _ = project(np.array([[0.0, Y1 + 0.09, 0.0]], dtype=np.float32), cols, rows, aspect)
        draw_star(char, col, int(round(tx[0])), int(round(ty[0])),
                  (2.1 + 2.3 * on) * (1.0 + 0.05 * np.sin(t * 4.0)), t, 1.18, aspect, flash=flash)

    # Festive message banner below the tree
    if t > T_MSG:
        row, x0 = rows - 9, (cols - len(MESSAGE)) // 2
        shown = min(len(MESSAGE), int((t - T_MSG) * 10))
        if shown > 0:
            char[row - 1:row + 2, max(x0 - 3, 0):x0 + shown + 3] = 0
            col[row - 1:row + 2, max(x0 - 3, 0):x0 + shown + 3] = 0.0
            for i, ch in enumerate(MESSAGE[:shown]):
                if ch != " ":
                    tint = (RED, GOLD, GREEN_BOX)[(i // 2 + int(t * 1.5)) % 3]
                    put(char, col, row, x0 + i, ch, tint, 0.95 + 0.25 * np.sin(t * 5.0 + i))

    return char, col, {
        "rotation": np.degrees(rot) % 360.0,
        "lights": int(np.sum(t >= light_t0)),
        "letters": int((char > 0).sum()),
    }


def find_font(family="mono", bold=False):
    if family == "sans":
        candidates = (
            ["/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
             "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf"]
            if bold else
            ["/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
             "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf"]
        )
    else:
        candidates = (
            ["/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
             "/usr/share/fonts/truetype/liberation/LiberationMono-Bold.ttf"]
            if bold else
            ["/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
             "/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf"]
        )
    for p in candidates:
        if os.path.exists(p):
            return p
    raise FileNotFoundError(f"Font not found for {family} bold={bold}")


class AsciiRenderer:
    """Vectorized ASCII + bloom + HUD frame renderer (1080x1296)."""

    def __init__(self, cols=COLS, rows=ROWS, cw=CW, ch=CH, font_px=FONT_PX, hud_px=HUD_PX):
        self.cols, self.rows, self.cw, self.ch = cols, rows, cw, ch
        self.w, self.h = cols * cw, rows * ch
        self.font = ImageFont.truetype(find_font("mono", bold=True), font_px)
        self.hud_font = ImageFont.truetype(find_font("mono", bold=False), hud_px)

        atlas = np.zeros((95, ch, cw), dtype=np.float32)
        for idx, code in enumerate(range(32, 127)):
            im = Image.new("L", (cw, ch), 0)
            dr = ImageDraw.Draw(im)
            bbox = dr.textbbox((0, 0), chr(code), font=self.font)
            ox = (cw - (bbox[2] - bbox[0])) // 2 - bbox[0]
            oy = (ch - (bbox[3] - bbox[1])) // 2 - bbox[1]
            dr.text((ox, oy), chr(code), fill=255, font=self.font)
            atlas[idx] = np.asarray(im, dtype=np.float32) / 255.0
        self.atlas = atlas

    def draw(self, char, col, t, info, show_brand=True):
        idx = np.where(char >= 32, np.clip(char.astype(np.int32) - 32, 0, 94), 0)
        rgb = self.atlas[idx][:, :, :, :, None] * (col[:, :, None, None, :] * 255.0)
        frame = rgb.transpose(0, 2, 1, 3, 4).reshape(self.h, self.w, 3)

        bright = np.maximum(frame - 95.0, 0.0)
        small = cv2.resize(bright, (self.w // 6, self.h // 6), interpolation=cv2.INTER_AREA)
        blur = cv2.GaussianBlur(small, (0, 0), sigmaX=2.5, sigmaY=2.5)
        bloom = cv2.resize(blur, (self.w, self.h), interpolation=cv2.INTER_LINEAR)

        img_f = np.clip(BG_RGB[None, None, :] + frame + bloom * 0.55, 0.0, 255.0).astype(np.uint8)
        pil_im = Image.fromarray(img_f, mode="RGB")
        dr = ImageDraw.Draw(pil_im)

        # Top-right timer + blinking gold indicator
        t_str = f"t {t:05.2f}s"
        tb = dr.textbbox((0, 0), t_str, font=self.hud_font)
        tx, ty = self.w - (tb[2] - tb[0]) - 26, 18
        dr.text((tx, ty), t_str, fill=ACCENT, font=self.hud_font)
        if int(t * 2.0) % 2 == 0:
            r = 5
            cx_dot, cy_dot = tx - 14, ty + (tb[3] - tb[1]) // 2 + 2
            dr.ellipse((cx_dot - r, cy_dot - r, cx_dot + r, cy_dot + r), fill=ACCENT)

        # Bottom-left telemetry (+ subtle nerd.dev mark on standalone video)
        lx = 24
        if show_brand:
            dr.text((lx, self.h - 116), BRAND, fill=SIGN_COL, font=self.hud_font)
        dr.text((lx, self.h - 74), f"rotation {info['rotation']:06.2f}°", fill=DIM, font=self.hud_font)
        dr.text((lx + 245, self.h - 74), f"lights {info['lights']:3d}", fill=DIM, font=self.hud_font)
        dr.text((lx, self.h - 42), f"letters {info['letters']:,}", fill=DIM, font=self.hud_font)

        return np.asarray(pil_im, dtype=np.uint8)

    def stamp_brand(self, frame_rgb):
        """Stamp subtle nerd.dev handle onto a copy of an already-rendered frame."""
        pil_im = Image.fromarray(frame_rgb.copy(), mode="RGB")
        ImageDraw.Draw(pil_im).text((24, self.h - 116), BRAND, fill=SIGN_COL, font=self.hud_font)
        return np.asarray(pil_im, dtype=np.uint8)


class LiveTypingCodePane:
    """
    Minimalist live-typing + active-line-highlighted terminal code pane:
    - Deep black canvas (3, 3, 5) seamlessly below the 3D ASCII Christmas tree
    - Crisp `nerd.dev` brand header + subtle `merry_chrismas.py · 60 fps` tag
    - Live character-by-character typing of our ACTUAL `merry_chrismas.py` code
      synchronized to each running stage of the animation
    - Active running line highlighted with a sleek slate glow band, crisp
      accent left-rail indicator, brightened line number, and white block cursor
    - Smooth upward 60 fps scrolling with top-edge fade into black.
    """

    def __init__(self, source_path, width=W, height=CODE_PANEL_H, duration=DURATION, brand=BRAND, filename=SCRIPT_NAME):
        self.w = width
        self.h = height
        self.duration = duration
        self.brand = brand
        self.filename = filename

        with open(source_path, "r", encoding="utf-8") as f:
            self.source = f.read()
        self.raw_lines = self.source.splitlines()

        self.brand_font = ImageFont.truetype(find_font("sans", bold=True), 34)
        self.tag_font = ImageFont.truetype(find_font("mono", bold=False), 19)
        self.code_font = ImageFont.truetype(find_font("mono", bold=False), 20)

        self.header_h = 84
        self.code_y0 = self.header_h
        self.code_h = self.h - self.header_h
        self.line_h = 29
        self.gutter_x = 58
        self.code_x = 128
        self.max_cols = 72
        self.char_adv = ImageDraw.Draw(Image.new("RGB", (10, 10))).textlength("M", font=self.code_font)

        self.char_colors = self._build_per_char_colors()
        self.rows, self.stage_schedule = self._build_timed_rows()

        self.top_fade = np.ones((self.code_h, 1, 1), dtype=np.float32)
        fade_px = 96
        self.top_fade[:fade_px, 0, 0] = np.linspace(0.0, 1.0, fade_px) ** 1.25

        self.header_img = self._render_header()

    def _build_per_char_colors(self):
        colors = [[TOK_DEFAULT] * len(line) for line in self.raw_lines]
        try:
            tokens = list(tokenize.generate_tokens(io.StringIO(self.source).readline))
        except tokenize.TokenError:
            tokens = []

        for idx, tok in enumerate(tokens):
            ttype, tstr, (srow, scol), (erow, ecol), _ = tok
            if ttype in (tokenize.NL, tokenize.NEWLINE, tokenize.INDENT, tokenize.DEDENT, tokenize.ENDMARKER):
                continue
            prev_str = tokens[idx - 1].string if idx > 0 else ""
            next_str = tokens[idx + 1].string if idx + 1 < len(tokens) else ""

            if ttype == tokenize.COMMENT:
                c = TOK_COMMENT
            elif ttype == tokenize.NAME:
                if keyword.iskeyword(tstr) or tstr in ("True", "False", "None"):
                    c = TOK_KEYWORD
                elif prev_str in ("def", "class"):
                    c = TOK_FUNC
                elif next_str == "(" or tstr in BUILTINS:
                    c = TOK_BUILTIN
                else:
                    c = TOK_DEFAULT
            else:
                c = TOK_DEFAULT

            if srow == erow and 1 <= srow <= len(colors):
                row_c = colors[srow - 1]
                for col_i in range(scol, min(ecol, len(row_c))):
                    row_c[col_i] = c
        return colors

    def _find_line(self, needle):
        for idx, line in enumerate(self.raw_lines, start=1):
            if needle in line:
                return idx
        return 1

    def _wrap_source_line(self, ln_1based):
        text = self.raw_lines[ln_1based - 1]
        cols_c = self.char_colors[ln_1based - 1]
        if not text.strip():
            return [{"ln": None, "src_ln": ln_1based, "text": "", "colors": [], "is_blank": True}]

        lead = len(text) - len(text.lstrip(" "))
        if len(text) <= self.max_cols:
            return [{"ln": ln_1based, "src_ln": ln_1based, "text": text, "colors": cols_c, "is_blank": False}]

        out = []
        pos = 0
        first = True
        while pos < len(text):
            indent = "" if first else (" " * min(lead + 4, 20))
            avail = self.max_cols - len(indent)
            chunk_end = min(len(text), pos + avail)
            if chunk_end < len(text):
                split_at = max(text.rfind(" ", pos + 1, chunk_end), text.rfind(",", pos + 1, chunk_end) + 1)
                if split_at > pos + 10:
                    chunk_end = split_at
            part_txt = indent + text[pos:chunk_end].rstrip()
            raw_slice = cols_c[pos:chunk_end]
            part_cols = ([TOK_DEFAULT] * len(indent)) + raw_slice[:len(part_txt) - len(indent)]
            out.append({
                "ln": ln_1based if first else None,
                "src_ln": ln_1based,
                "text": part_txt,
                "colors": part_cols,
                "is_blank": False,
            })
            pos = chunk_end
            while pos < len(text) and text[pos] == " ":
                pos += 1
            first = False
        return out

    def _build_timed_rows(self):
        # Complete, unbroken function/section boundaries — never skips lines mid-function
        l_build = self._find_line("def build_tree():")
        l_inner = self._find_line("# 2. Inner pine core")
        l_garland = self._find_line("# 3. Gold tinsel garland")
        l_baubles = self._find_line("# 4. Glossy red & gold baubles")
        l_gifts = self._find_line("# 6. Six wrapped presents")
        l_build_end = self._find_line("return cloud.pack(), light_t0")

        l_star = self._find_line("def draw_star(")
        l_star_end = self._find_line("put(char, col, int(y), int(x), ch, tint, pwr)")

        l_msg = self._find_line("# Festive message banner")
        l_grid_end = self._find_line('"letters": int((char > 0).sum()),') + 1

        l_draw = self._find_line("def draw(self, char, col, t, info")
        l_draw_end = self._find_line("return np.asarray(pil_im, dtype=np.uint8)")

        # (start_t, end_t, line_start, line_end, add_separator_before)
        # Note: all 5 build_tree() sub-stages are 100% contiguous with zero skipped lines!
        stages = [
            (0.00,  4.80, l_build,   l_inner - 1,   False),
            (4.80,  6.25, l_inner,   l_garland - 1, False),
            (6.25,  8.15, l_garland, l_baubles - 1, False),
            (8.15,  9.55, l_baubles, l_gifts - 1,   False),
            (9.55, 11.60, l_gifts,   l_build_end,   False),
            (11.60, 13.05, l_star,   l_star_end,    True),
            (13.05, 16.00, l_msg,    l_grid_end,    True),
            (16.00, 20.00, l_draw,   l_draw_end,    True),
        ]

        rows = []
        schedule = []
        cum_chars = 0

        for t0, t1, a, b, add_sep in stages:
            if add_sep:
                rows.append({"ln": None, "src_ln": -1, "text": "", "colors": [], "is_blank": True, "cum0": cum_chars, "cum1": cum_chars})
            stage_c0 = cum_chars
            for ln in range(max(1, a), min(len(self.raw_lines), b) + 1):
                if not self.raw_lines[ln - 1].strip():
                    continue
                for r in self._wrap_source_line(ln):
                    n_type = max(1, len(r["text"].lstrip(" ")))
                    r["lead"] = len(r["text"]) - len(r["text"].lstrip(" "))
                    r["cum0"] = cum_chars
                    cum_chars += n_type + 2
                    r["cum1"] = cum_chars
                    rows.append(r)
            schedule.append((t0, t1, stage_c0, cum_chars))

        return rows, schedule

    def _render_header(self):
        img = Image.new("RGB", (self.w, self.header_h), TERM_BG)
        dr = ImageDraw.Draw(img)
        dr.text((self.gutter_x, 22), self.brand, fill=BRAND_COL, font=self.brand_font)
        tag = f"{self.filename}  ·  60 fps"
        tw = dr.textlength(tag, font=self.tag_font)
        dr.text((self.w - tw - 56, 33), tag, fill=FILE_TAG_COL, font=self.tag_font)
        return np.asarray(img, dtype=np.uint8)

    def _typed_chars_at(self, t):
        for t0, t1, c0, c1 in self.stage_schedule:
            if t <= t1:
                frac = np.clip((t - t0) / max(t1 - t0, 1e-6), 0.0, 1.0)
                return c0 + frac * (c1 - c0)
        return float(self.stage_schedule[-1][3])

    def draw(self, t):
        typed = self._typed_chars_at(t)

        active_idx = 0
        for i, r in enumerate(self.rows):
            if r["cum0"] <= typed:
                active_idx = i
            else:
                break

        act_r = self.rows[active_idx]
        active_src_ln = act_r["src_ln"]
        row_span = max(act_r["cum1"] - act_r["cum0"], 1)
        row_frac = np.clip((typed - act_r["cum0"]) / row_span, 0.0, 1.0)
        smooth_active_row = active_idx + row_frac * 0.25

        target_bottom_y = self.code_h - 62.0
        scroll_y = max(0.0, (smooth_active_row + 1.0) * self.line_h - target_bottom_y)

        code_im = Image.new("RGB", (self.w, self.code_h), TERM_BG)
        dr = ImageDraw.Draw(code_im)

        first_vis = max(0, int(scroll_y // self.line_h) - 1)
        last_vis = min(len(self.rows) - 1, active_idx)

        # 1. Draw sleek active-execution line highlight band behind the running statement
        for i in range(first_vis, last_vis + 1):
            r = self.rows[i]
            if r["is_blank"]:
                continue
            if r["src_ln"] == active_src_ln and active_src_ln > 0:
                y = int(round(i * self.line_h - scroll_y))
                if -self.line_h <= y <= self.code_h:
                    # Subtle luminous slate highlight spanning full code pane width
                    dr.rectangle([34, y - 3, self.w - 34, y + self.line_h - 4], fill=(20, 24, 38))
                    # Crisp 3px gold accent indicator rail on left edge of running line
                    dr.rectangle([34, y - 3, 37, y + self.line_h - 4], fill=ACCENT)

        # 2. Render gutter line numbers, syntax-highlighted text, and white block cursor
        for i in range(first_vis, last_vis + 1):
            r = self.rows[i]
            y = int(round(i * self.line_h - scroll_y))
            if y < -self.line_h or y > self.code_h or r["is_blank"]:
                continue

            is_active_stmt = (r["src_ln"] == active_src_ln and active_src_ln > 0)
            if r["ln"] is not None:
                g_col = (210, 214, 228) if is_active_stmt else GUTTER_COL
                dr.text((self.gutter_x, y), f"{r['ln']:3d}", fill=g_col, font=self.code_font)

            text = r["text"]
            colors = r["colors"]
            if i < active_idx:
                vis_len = len(text)
            else:
                typed_in_row = int(max(0, typed - r["cum0"]))
                vis_len = min(len(text), r["lead"] + typed_in_row)

            if vis_len > 0:
                run_start = 0
                while run_start < vis_len:
                    col_c = colors[run_start] if run_start < len(colors) else TOK_DEFAULT
                    if is_active_stmt:
                        col_c = tuple(min(255, int(v * 1.12)) for v in col_c)
                    run_end = run_start + 1
                    while run_end < vis_len and (colors[run_end] if run_end < len(colors) else TOK_DEFAULT) == (colors[run_start] if run_start < len(colors) else TOK_DEFAULT):
                        run_end += 1
                    seg = text[run_start:run_end]
                    dr.text((self.code_x + run_start * self.char_adv, y), seg, fill=col_c, font=self.code_font)
                    run_start = run_end

            if i == active_idx:
                cx = int(round(self.code_x + vis_len * self.char_adv)) + 2
                dr.rectangle([cx, y + 2, cx + 6, y + 23], fill=CURSOR_COL)

        code_arr = np.asarray(code_im, dtype=np.float32)
        bg_arr = np.array(TERM_BG, dtype=np.float32)
        faded = bg_arr[None, None, :] * (1.0 - self.top_fade) + code_arr * self.top_fade
        code_rgb = np.clip(faded, 0.0, 255.0).astype(np.uint8)
        return np.vstack([self.header_img, code_rgb])


def _spawn_ffmpeg(output_path, width, height, fps, audio_path=None):
    cmd = [
        "ffmpeg", "-y", "-v", "error",
        "-f", "rawvideo", "-vcodec", "rawvideo",
        "-pix_fmt", "rgb24",
        "-s", f"{width}x{height}",
        "-r", str(fps),
        "-i", "-",
    ]
    if audio_path and os.path.exists(audio_path):
        cmd += ["-i", audio_path, "-c:a", "aac", "-b:a", "192k", "-shortest"]
    cmd += [
        "-c:v", "libx264",
        "-preset", "medium",
        "-crf", "16",
        "-pix_fmt", "yuv420p",
        "-movflags", "+faststart",
        output_path,
    ]
    return subprocess.Popen(cmd, stdin=subprocess.PIPE)


def render_videos(tree_out=None, split_out=None, audio_path=None, duration=DURATION, fps=FPS):
    print("Building 3D ASCII Christmas Tree scene...")
    scene, light_t0 = build_tree()
    print(f"  Total 3D particles: {len(scene['p']):,}")

    renderer = AsciiRenderer(COLS, ROWS, CW, CH, FONT_PX, HUD_PX)
    snow_sys = SnowSystem(COLS, ROWS, count=460)
    code_pane = LiveTypingCodePane(os.path.abspath(__file__), width=W, height=CODE_PANEL_H, duration=duration) if split_out else None

    total_frames = int(round(duration * fps))
    procs = []
    if tree_out:
        print(f"  -> Tree video ({fps}fps) : {tree_out} ({W}x{H})")
        procs.append(("tree", tree_out, _spawn_ffmpeg(tree_out, W, H, fps, audio_path)))
    if split_out:
        print(f"  -> Split video ({fps}fps): {split_out} ({W}x{SPLIT_H})")
        procs.append(("split", split_out, _spawn_ffmpeg(split_out, W, SPLIT_H, fps, audio_path)))

    t_start = time.time()
    for f in range(total_frames):
        t = f / float(fps)
        char, col, info = render_frame_grid(scene, light_t0, snow_sys, t, COLS, ROWS, CH / CW)

        # Render bloom once per frame, then stamp nerd.dev HUD onto copy for standalone tree video
        top_base = renderer.draw(char, col, t, info, show_brand=False)

        for kind, _, proc in procs:
            if kind == "tree":
                proc.stdin.write(renderer.stamp_brand(top_base).tobytes())
            else:
                bottom_rgb = code_pane.draw(t)
                proc.stdin.write(np.vstack([top_base, bottom_rgb]).tobytes())

        if (f + 1) % (fps * 2) == 0 or f == total_frames - 1:
            elapsed = time.time() - t_start
            print(f"  Frame {f+1:4d}/{total_frames} (t={t:5.2f}s, lights={info['lights']:3d}, letters={info['letters']:,}) [{elapsed:.1f}s]")

    for kind, path, proc in procs:
        proc.stdin.close()
        ret = proc.wait()
        if ret != 0:
            raise RuntimeError(f"ffmpeg ({kind}) failed with status {ret}")
        print(f"Saved {kind} -> {path} ({os.path.getsize(path) / (1024 * 1024):.2f} MiB)")


def main():
    parser = argparse.ArgumentParser(description="merry_chrismas.py — 60fps ASCII Christmas Tree videos (nerd.dev)")
    parser.add_argument("--mode", choices=["tree", "split", "both"], default="both")
    parser.add_argument("--tree-out", default="merry_chrismas_60fps.mp4")
    parser.add_argument("--split-out", default="merry_chrismas_code_60fps.mp4")
    parser.add_argument("--audio", default="last_christmas_clip.m4a")
    parser.add_argument("--duration", type=float, default=DURATION)
    parser.add_argument("--fps", type=int, default=FPS)
    args = parser.parse_args()

    render_videos(
        tree_out=args.tree_out if args.mode in ("tree", "both") else None,
        split_out=args.split_out if args.mode in ("split", "both") else None,
        audio_path=args.audio,
        duration=args.duration,
        fps=args.fps,
    )


if __name__ == "__main__":
    main()
