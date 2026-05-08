#!/usr/bin/env python3
"""
Teichmüller geodesic flow as a 3D torus deformation.

Left panel:  Upper half-plane ℍ ≅ T(T²), showing the highlighted geodesic
             (semicircle centre 0, radius 1) with a moving marker.
Right panel: The flat torus ℂ/(ℤ + τℤ) embedded in ℝ³, deforming as τ
             moves along the geodesic.

3D embedding for τ = x + iy:
  R     = 2.0            (major radius, fixed)
  r     = R·y / (1+y)   (tube radius; r → 0 as y → 0, r → R as y → ∞)
  φ*    = φ + x·θ       (meridional shear encoding Re τ)
  X     = (R + r cos φ*) cos θ
  Y     = (R + r cos φ*) sin θ
  Z     =  r sin φ*

Geodesic animated:  γ(t) = −tanh t + i sech t  (endpoint −1 to +1, top at τ=i)
  t = 0  →  τ = i          square torus   (symmetric, r = 1, no shear)
  t → ±∞ →  τ → ∓1 + 0i   degenerating   (thin tube, maximum shear)
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import cm
import matplotlib.animation as animation
from mpl_toolkits.mplot3d import Axes3D   # noqa: F401

# ── geodesic ──────────────────────────────────────────────────────────────

T_MAX    = 1.75           # geodesic range
N_HALF   = 90             # frames per half-period
t_half   = np.linspace(-T_MAX, T_MAX, N_HALF)
t_anim   = np.concatenate([t_half, t_half[::-1]])   # bounce-loop
N_TOTAL  = len(t_anim)

def tau_geo(t):
    """γ(t) = −tanh t + i sech t."""
    return -np.tanh(t) + 1j / np.cosh(t)

# ── torus mesh ────────────────────────────────────────────────────────────

N_THETA, N_PHI = 64, 32
THETA, PHI = np.meshgrid(
    np.linspace(0, 2 * np.pi, N_THETA),
    np.linspace(0, 2 * np.pi, N_PHI),
)
R_MAJ = 2.0

def torus_surface(tau_val):
    """Return (X, Y, Z, facecolors) for the torus at τ = tau_val."""
    x = float(tau_val.real)
    y = float(tau_val.imag)
    r       = R_MAJ * y / (1.0 + y)
    phi_eff = PHI + x * THETA                          # shear
    X = (R_MAJ + r * np.cos(phi_eff)) * np.cos(THETA)
    Y = (R_MAJ + r * np.cos(phi_eff)) * np.sin(THETA)
    Z = r * np.sin(phi_eff)
    # colour by normalised φ* — makes shear visually obvious
    C = cm.twilight_shifted((phi_eff % (2 * np.pi)) / (2 * np.pi))
    return X, Y, Z, C

# ── figure ────────────────────────────────────────────────────────────────

BG = '#06060f'
fig = plt.figure(figsize=(13, 6.5), facecolor=BG)
ax2d = fig.add_subplot(1, 2, 1, facecolor='#090916')
ax3d = fig.add_subplot(1, 2, 2, projection='3d')
ax3d.set_facecolor(BG)

# ── left: 2D upper half-plane ─────────────────────────────────────────────

ax2d.set_xlim(-1.5, 1.5)
ax2d.set_ylim( 0.0, 2.0)
ax2d.set_aspect('equal')
ax2d.set_xlabel(r'$\mathrm{Re}(\tau)$', color='#888899', fontsize=11)
ax2d.set_ylabel(r'$\mathrm{Im}(\tau)$', color='#888899', fontsize=11,
                rotation=0, labelpad=18)
ax2d.set_title(r'$\mathcal{T}(T^2)\cong\mathbb{H}$', color='white', fontsize=13)
ax2d.tick_params(colors='#666688')
for sp in ax2d.spines.values():
    sp.set_edgecolor('#1a1a33')
ax2d.axhline(0, color='#252545', lw=1.0)

# Faint geodesic web
T_BG = np.linspace(-5, 5, 600)
for x0 in np.linspace(-1.4, 1.4, 15):
    pts = x0 + 1j * 0.02 * np.exp(T_BG)
    ax2d.plot(pts.real[pts.imag < 2.05], pts.imag[pts.imag < 2.05],
              color='#141430', lw=0.35)
for cv in np.linspace(-1.5, 1.5, 9):
    for rv in [0.25, 0.5, 0.85, 1.2, 1.6]:
        pts = cv - rv * np.tanh(T_BG) + 1j * rv / np.cosh(T_BG)
        m = (pts.imag > 0.005) & (pts.imag < 2.05) & (np.abs(pts.real) < 1.55)
        ax2d.plot(pts.real[m], pts.imag[m], color='#141430', lw=0.35)

# Fundamental domain boundary
th = np.linspace(np.pi / 3, 2 * np.pi / 3, 200)
ax2d.plot(np.cos(th), np.sin(th),              color='#5555bb', lw=1.5, alpha=0.8)
ax2d.plot([-0.5, -0.5], [np.sqrt(3)/2, 2.0],  color='#5555bb', lw=1.5, alpha=0.8)
ax2d.plot([ 0.5,  0.5], [np.sqrt(3)/2, 2.0],  color='#5555bb', lw=1.5, alpha=0.8)
ax2d.text(0, 1.55, r'$\mathcal{M}(T^2)$', color='#5555bb',
          fontsize=11, ha='center', alpha=0.6)

# Highlighted geodesic
t_path = np.linspace(-T_MAX - 0.1, T_MAX + 0.1, 400)
gp = tau_geo(t_path)
ax2d.plot(gp.real, gp.imag, color='#44aaff', lw=2.0, alpha=0.75, zorder=4,
          label=r'$\gamma(t)=-\tanh t+i\,\mathrm{sech}\,t$')

# τ=i (square torus)
ax2d.plot(0, 1, 'o', ms=7, color='#ffdd55', zorder=6)
ax2d.text(0.07, 1.03, r'$i$', color='#ffdd55', fontsize=11)
ax2d.legend(loc='upper left', facecolor='#0e0e1e', edgecolor='#333355',
            labelcolor='#aaccff', fontsize=8, framealpha=0.85)

# Animated 2D objects
trail2d, = ax2d.plot([], [], '-',  color='#ff4488', lw=1.5, alpha=0.55, zorder=7)
dot2d,   = ax2d.plot([], [], 'o',  ms=10, color='#ff4488', zorder=8,
                     markeredgecolor='white', markeredgewidth=0.7)
tau_lbl  = ax2d.text(0.04, 0.05, '', color='#ccccff', fontsize=9.5,
                     transform=ax2d.transAxes, ha='left', va='bottom')

# ── right: 3D torus ───────────────────────────────────────────────────────

ax3d.grid(False)
for attr in ['xaxis', 'yaxis', 'zaxis']:
    pane = getattr(ax3d, attr).pane
    pane.fill = False
    pane.set_edgecolor('#0c0c1e')
ax3d.set_xlim(-3.2, 3.2)
ax3d.set_ylim(-3.2, 3.2)
ax3d.set_zlim(-1.8, 1.8)
ax3d.set_box_aspect([1, 1, 0.55])
ax3d.set_axis_off()
ax3d.set_title(r'$\mathbb{C}/(\mathbb{Z}+\tau\mathbb{Z})$ in $\mathbb{R}^3$',
               color='white', fontsize=12, pad=4)
ax3d.view_init(elev=22, azim=-50)

# Annotation lines at the rim for reference
ring_th = np.linspace(0, 2 * np.pi, 200)
ax3d.plot((R_MAJ) * np.cos(ring_th), (R_MAJ) * np.sin(ring_th),
          np.zeros(200), color='#333355', lw=0.6, alpha=0.5)

# Initial surface
X0, Y0, Z0, C0 = torus_surface(tau_geo(0.0))
surf_h = [ax3d.plot_surface(X0, Y0, Z0, facecolors=C0,
                             rstride=1, cstride=1,
                             linewidth=0, antialiased=True, shade=True)]

fig.tight_layout(pad=1.5)

# ── animation ─────────────────────────────────────────────────────────────

TRAIL_LEN = 28

def init():
    trail2d.set_data([], [])
    dot2d.set_data([], [])
    tau_lbl.set_text('')
    return [trail2d, dot2d, tau_lbl]

def update(frame):
    t   = t_anim[frame]
    tau = tau_geo(t)

    # 2D marker
    lo  = max(0, frame - TRAIL_LEN)
    tr  = tau_geo(t_anim[lo:frame + 1])
    trail2d.set_data(tr.real, tr.imag)
    dot2d.set_data([tau.real], [tau.imag])
    sign = '+' if tau.imag >= 0 else ''
    tau_lbl.set_text(r'$\tau = {:.3f}{}{:.3f}i$'.format(
        tau.real, '+' if tau.imag >= 0 else '', tau.imag))

    # 3D torus
    X, Y, Z, C = torus_surface(tau)
    surf_h[0].remove()
    surf_h[0] = ax3d.plot_surface(X, Y, Z, facecolors=C,
                                   rstride=1, cstride=1,
                                   linewidth=0, antialiased=True, shade=True)
    return [trail2d, dot2d, tau_lbl]

anim = animation.FuncAnimation(
    fig, update, init_func=init,
    frames=N_TOTAL, interval=55, blit=False
)

OUT = 'teichmuller_torus_deformation.gif'
print(f'Rendering {N_TOTAL} frames …')
anim.save(OUT, writer='pillow', fps=16, dpi=100)
print(f'Saved  →  {OUT}')
plt.close()
