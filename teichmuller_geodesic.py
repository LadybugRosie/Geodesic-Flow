#!/usr/bin/env python3
"""
Geodesic flow in Teichmüller space of the torus.

T(T²) ≅ upper half-plane ℍ = {τ = x+iy : y > 0}
with Poincaré metric  ds² = (dx² + dy²) / y²
(which coincides with the Teichmüller metric for genus-1 surfaces).

Geodesics of ℍ (both unit-speed parametrised):
  vertical     γ(t) = x₀ + i y₀ eᵗ          |γ'|/Im γ = y₀eᵗ / y₀eᵗ = 1 ✓
  semicircle   γ(t) = c − r tanh t + i r sech t
                 |γ'|² = r² sech⁴t + r² tanh²t sech²t = r² sech²t
                 Im γ  = r sech t  →  |γ'|/Im γ = 1                      ✓

The fundamental domain of PSL(2,ℤ) acting on ℍ:
  F = { τ : |τ| ≥ 1,  |Re τ| ≤ ½ }
represents the moduli space M(T²) of flat tori up to isometry.

Special points:
  τ = i            square torus  (Z[i]-lattice)
  τ = e^{iπ/3}     hexagonal torus (Eisenstein lattice)
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib import cm
from matplotlib.patches import Polygon
from matplotlib.collections import PatchCollection

# ── geodesic parametrizations ─────────────────────────────────────────────

def vert(x0: float, y0: float, t: np.ndarray) -> np.ndarray:
    return x0 + 1j * y0 * np.exp(t)

def circ(c: float, r: float, t: np.ndarray) -> np.ndarray:
    return (c - r * np.tanh(t)) + 1j * (r / np.cosh(t))

# ── particles  (x0_or_center, y0_or_radius, t_offset) ────────────────────

VERT_P = [
    (-0.40, 1.05, -0.5),
    (-0.20, 0.92, -0.9),
    ( 0.00, 1.02, -0.3),
    ( 0.20, 0.88, -1.1),
    ( 0.40, 1.10, -0.6),
    (-0.10, 1.45, -1.3),
    ( 0.10, 1.28, -0.2),
    ( 0.00, 1.90, -1.6),
]

CIRC_P = [
    (-1.50, 1.00, -1.5),
    (-0.50, 0.75, -0.8),
    ( 0.00, 1.15,  0.0),
    ( 0.50, 0.75, -0.8),
    ( 1.50, 1.00, -1.5),
    (-1.00, 1.45, -0.5),
    ( 1.00, 1.45, -0.5),
    (-0.75, 0.48, -0.3),
    ( 0.75, 0.48, -0.3),
    (-1.80, 0.58, -1.0),
    ( 1.80, 0.58, -1.0),
    ( 0.00, 2.40,  0.5),
]

# ── display constants ──────────────────────────────────────────────────────

BG    = '#06060f'
FD    = '#0c0c20'
BORD  = '#5555bb'
TICK  = '#666688'
GEO   = '#141430'
XMIN, XMAX = -2.3, 2.3
YMIN, YMAX =  0.0, 4.4

TRAIL    = 50
DT       = 0.045
T0       = -2.5
N_FRAMES = 140

# ── figure ────────────────────────────────────────────────────────────────

fig, ax = plt.subplots(figsize=(9, 9), facecolor=BG)
ax.set_facecolor(BG)
ax.set_xlim(XMIN, XMAX)
ax.set_ylim(YMIN, YMAX)
ax.set_aspect('equal')
ax.set_xlabel(r'$\mathrm{Re}(\tau)$', color=TICK, fontsize=13)
ax.set_ylabel(r'$\mathrm{Im}(\tau)$', color=TICK, fontsize=13,
              rotation=0, labelpad=22)
ax.set_title(
    r'Geodesic Flow in Teichmüller Space of the Torus'  '\n'
    r'$\mathcal{T}(T^2) \cong \mathbb{H},\quad'
    r'\mathrm{d}s^2 = (\mathrm{d}x^2+\mathrm{d}y^2)/y^2$',
    color='white', fontsize=13, pad=12
)
ax.tick_params(colors=TICK, labelsize=10)
for sp in ax.spines.values():
    sp.set_edgecolor('#1a1a33')

# real axis (∂ℍ)
ax.axhline(0, color='#252545', lw=1.0, zorder=0)

# ── background geodesic web ────────────────────────────────────────────────

T_S = np.linspace(-5, 5, 800)
for x0 in np.linspace(XMIN, XMAX, 20):
    pts = vert(x0, 0.02, T_S)
    m = (pts.imag > 0.005) & (pts.imag < YMAX)
    ax.plot(pts.real[m], pts.imag[m], color=GEO, lw=0.4, zorder=1)

for cv in np.linspace(-2.5, 2.5, 11):
    for rv in [0.25, 0.55, 0.95, 1.50, 2.20]:
        pts = circ(cv, rv, T_S)
        m = (pts.imag > 0.005) & (pts.imag < YMAX) & (np.abs(pts.real) < XMAX)
        ax.plot(pts.real[m], pts.imag[m], color=GEO, lw=0.4, zorder=1)

# ── fundamental domain polygon ─────────────────────────────────────────────

N_ARC = 300
th = np.linspace(np.pi / 3, 2 * np.pi / 3, N_ARC)
arc_x, arc_y = np.cos(th), np.sin(th)
y_cap = YMAX
fd_verts = np.vstack([
    np.column_stack([arc_x, arc_y]),
    [[-0.5, np.sqrt(3) / 2], [-0.5, y_cap], [0.5, y_cap], [0.5, np.sqrt(3) / 2]],
])
poly = Polygon(fd_verts, closed=True,
               facecolor=FD, edgecolor=BORD,
               linewidth=1.8, alpha=0.9, zorder=2)
ax.add_patch(poly)

# domain boundary drawn on top for crispness
ax.plot(arc_x, arc_y, color=BORD, lw=1.8, alpha=0.85, zorder=3)
# vertical sides — only the visible portion
y_lo = np.sqrt(3) / 2
ax.plot([-0.5, -0.5], [y_lo, y_cap], color=BORD, lw=1.8, alpha=0.85, zorder=3)
ax.plot([ 0.5,  0.5], [y_lo, y_cap], color=BORD, lw=1.8, alpha=0.85, zorder=3)

ax.text(0.0, 2.7, r'$\mathcal{M}(T^2)$',
        color=BORD, fontsize=17, ha='center', va='center',
        alpha=0.65, zorder=4)

# ── special points ─────────────────────────────────────────────────────────

ax.plot(0, 1, 'o', ms=8, color='#ffdd55', zorder=8,
        label=r'$\tau = i$  (square torus)')
ax.annotate(r'$i$', (0, 1), xytext=(0.10, 1.07),
            color='#ffdd55', fontsize=12, zorder=8)

rho = np.exp(1j * np.pi / 3)
ax.plot(rho.real, rho.imag, 'o', ms=8, color='#ff77aa', zorder=8,
        label=r'$\tau = e^{i\pi/3}$  (hexagonal torus)')
ax.annotate(r'$e^{i\pi/3}$', (rho.real, rho.imag), xytext=(-0.48, rho.imag + 0.11),
            color='#ff77aa', fontsize=11, zorder=8)

ax.legend(loc='upper right',
          facecolor='#0e0e1e', edgecolor='#333355',
          labelcolor='white', fontsize=10, framealpha=0.88)

# ── animated artists ───────────────────────────────────────────────────────

cmap_v = cm.cool
cmap_c = cm.plasma

NV, NC = len(VERT_P), len(CIRC_P)

trail_v = [ax.plot([], [], lw=1.8, color=cmap_v(i / NV), alpha=0, zorder=5)[0]
           for i in range(NV)]
dot_v   = [ax.plot([], [], 'o', ms=6, color=cmap_v(i / NV),
                   markeredgecolor='white', markeredgewidth=0.5, zorder=9)[0]
           for i in range(NV)]

trail_c = [ax.plot([], [], lw=1.8, color=cmap_c(i / NC), alpha=0, zorder=5)[0]
           for i in range(NC)]
dot_c   = [ax.plot([], [], 'o', ms=6, color=cmap_c(i / NC),
                   markeredgecolor='white', markeredgewidth=0.5, zorder=9)[0]
           for i in range(NC)]

all_art = trail_v + dot_v + trail_c + dot_c

def init():
    for a in all_art:
        a.set_data([], [])
    return all_art

def update(frame):
    t = T0 + frame * DT
    ts_trail = np.linspace(t - TRAIL * DT * 0.75, t, TRAIL)

    for i, (x0, y0, off) in enumerate(VERT_P):
        pts = vert(x0, y0, ts_trail + off)
        m = (pts.imag > 0.005) & (pts.imag < YMAX)
        trail_v[i].set_data(pts.real[m], pts.imag[m])
        trail_v[i].set_alpha(0.75)
        cur = vert(x0, y0, t + off)
        if 0.005 < cur.imag < YMAX:
            dot_v[i].set_data([cur.real], [cur.imag])
        else:
            dot_v[i].set_data([], [])

    for i, (cv, rv, off) in enumerate(CIRC_P):
        pts = circ(cv, rv, ts_trail + off)
        m = (pts.imag > 0.005) & (pts.imag < YMAX) & (np.abs(pts.real) < XMAX)
        trail_c[i].set_data(pts.real[m], pts.imag[m])
        trail_c[i].set_alpha(0.75)
        cur = circ(cv, rv, t + off)
        if 0.005 < cur.imag < YMAX and abs(cur.real) < XMAX:
            dot_c[i].set_data([cur.real], [cur.imag])
        else:
            dot_c[i].set_data([], [])

    return all_art

anim = animation.FuncAnimation(
    fig, update, init_func=init,
    frames=N_FRAMES, interval=50, blit=True
)

OUT = 'teichmuller_geodesic_flow.gif'
print(f"Rendering {N_FRAMES} frames …")
anim.save(OUT, writer='pillow', fps=20, dpi=110)
print(f"Saved  →  {OUT}")
plt.close()
