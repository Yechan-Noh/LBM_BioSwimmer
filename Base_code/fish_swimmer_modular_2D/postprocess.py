#!/usr/bin/env python
"""
postprocess.py — Publication-quality plots from fish_dump_2d.txt.

Reads the tab-separated dump file produced by the 2D fish swimmer simulation
and generates separate PNG figures for each physical quantity group.

Output directory: ./tmp/plots/
"""

import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, ScalarFormatter

# ============================================================================
# Style: clean academic (JFM / PoF style)
# ============================================================================
plt.rcParams.update({
    # Font
    "font.family":       "serif",
    "font.serif":        ["Times New Roman", "DejaVu Serif", "serif"],
    "font.size":         11,
    "mathtext.fontset":  "cm",

    # Axes
    "axes.linewidth":    0.8,
    "axes.labelsize":    12,
    "axes.titlesize":    13,
    "axes.grid":         True,
    "axes.grid.which":   "major",

    # Grid
    "grid.linewidth":    0.4,
    "grid.alpha":        0.5,
    "grid.linestyle":    "-",

    # Ticks
    "xtick.direction":   "in",
    "ytick.direction":   "in",
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.minor.width": 0.4,
    "ytick.minor.width": 0.4,
    "xtick.top":         True,
    "ytick.right":       True,
    "xtick.labelsize":   10,
    "ytick.labelsize":   10,

    # Lines
    "lines.linewidth":   1.2,

    # Legend
    "legend.fontsize":   9,
    "legend.framealpha":  0.9,
    "legend.edgecolor":  "0.7",
    "legend.fancybox":   False,

    # Figure
    "figure.dpi":        200,
    "savefig.dpi":       300,
    "savefig.bbox":      "tight",
    "savefig.pad_inches": 0.05,
})

# Distinct colors for x, y components
C = {"x": "#1f77b4", "y": "#d62728", "z": "#2ca02c"}


def load_data(path):
    """Load tab-separated dump file, return dict of numpy arrays.
    Skips comment lines starting with '#' and reads the first
    non-comment line as the header."""
    with open(path, "r") as f:
        metadata = []
        for line in f:
            if line.startswith("#"):
                metadata.append(line.strip())
            else:
                header = line.strip().split("\t")
                break
    raw = np.loadtxt(path, comments="#", skiprows=len(metadata) + 1, delimiter="\t")
    if raw.ndim == 1:
        raw = raw.reshape(1, -1)
    data = {}
    for i, col in enumerate(header):
        data[col] = raw[:, i]
    # Print metadata if present
    if metadata:
        for m in metadata:
            print(f"  {m}")
    return data, header


def make_fig(nrows=1, ncols=1, w=5.5, h_per_row=2.8):
    fig, axes = plt.subplots(nrows, ncols, figsize=(w, h_per_row * nrows),
                             squeeze=False)
    return fig, axes


def format_ax(ax, xlabel, ylabel, legend=True):
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=6))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
    fmt = ScalarFormatter(useMathText=True)
    fmt.set_powerlimits((-3, 3))
    ax.yaxis.set_major_formatter(fmt)
    if legend:
        ax.legend(loc="best")


def save(fig, outdir, name):
    path = os.path.join(outdir, name)
    fig.savefig(path)
    plt.close(fig)
    print(f"  saved: {path}")


# ============================================================================
# Individual plot functions (2D variant)
# ============================================================================

def plot_forces(d, outdir):
    fig, axes = make_fig(1, 1)
    ax = axes[0, 0]
    t = d["t[s]"]
    ax.plot(t, d["Fx[N/m]"] * 1e3, color=C["x"], label=r"$F_x$ (lateral)")
    ax.plot(t, d["Fy[N/m]"] * 1e3, color=C["y"], label=r"$F_y$ (axial)")
    format_ax(ax, r"$t$ [s]", r"Force [mN/m]")
    ax.set_title("Hydrodynamic force on body (2D, per unit depth)")
    save(fig, outdir, "forces.png")


def plot_torque(d, outdir):
    fig, axes = make_fig(1, 1)
    ax = axes[0, 0]
    t = d["t[s]"]
    ax.plot(t, d["Tz[N]"] * 1e6, color=C["z"], label=r"$\tau_z$")
    format_ax(ax, r"$t$ [s]", r"Torque [$\mu$N]")
    ax.set_title("Hydrodynamic torque (Z-axis, per unit depth)")
    save(fig, outdir, "torque.png")


def plot_position(d, outdir):
    fig, axes = make_fig(1, 1)
    ax = axes[0, 0]
    t = d["t[s]"]
    ax.plot(t, d["Xx[m]"] * 1e3, color=C["x"], label=r"$X_x$ (lateral)")
    ax.plot(t, d["Xy[m]"] * 1e3, color=C["y"], label=r"$X_y$ (axial)")
    format_ax(ax, r"$t$ [s]", r"Position [mm]")
    ax.set_title("Center-of-mass position (2D)")
    save(fig, outdir, "position.png")


def plot_velocity(d, outdir):
    fig, axes = make_fig(1, 1)
    ax = axes[0, 0]
    t = d["t[s]"]
    ax.plot(t, d["Ux[m/s]"] * 1e3, color=C["x"], label=r"$U_x$ (lateral)")
    ax.plot(t, d["Uy[m/s]"] * 1e3, color=C["y"], label=r"$U_y$ (axial)")
    format_ax(ax, r"$t$ [s]", r"Velocity [mm/s]")
    ax.set_title("Center-of-mass velocity (2D)")
    save(fig, outdir, "velocity.png")


def plot_angle(d, outdir):
    fig, axes = make_fig(1, 1)
    ax = axes[0, 0]
    t = d["t[s]"]
    r2d = 180.0 / np.pi
    ax.plot(t, d["angle[rad]"] * r2d, color=C["z"], label=r"$\theta$ (yaw)")
    format_ax(ax, r"$t$ [s]", r"Angle [$^\circ$]")
    ax.set_title("Body rotation angle")
    save(fig, outdir, "angle.png")


def plot_angular_velocity(d, outdir):
    fig, axes = make_fig(1, 1)
    ax = axes[0, 0]
    t = d["t[s]"]
    ax.plot(t, d["omega[rad/s]"], color=C["z"], label=r"$\omega_z$")
    format_ax(ax, r"$t$ [s]", r"Angular velocity [rad/s]")
    ax.set_title("Angular velocity (Z-axis)")
    save(fig, outdir, "angular_velocity.png")


def plot_fluid_velocity(d, outdir):
    fig, axes = make_fig(1, 1)
    ax = axes[0, 0]
    t = d["t[s]"]
    ax.plot(t, d["Ux_fluid[m/s]"] * 1e3, color=C["x"], label=r"$\bar{u}_x^{\,\mathrm{fluid}}$")
    ax.plot(t, d["Uy_fluid[m/s]"] * 1e3, color=C["y"], label=r"$\bar{u}_y^{\,\mathrm{fluid}}$")
    format_ax(ax, r"$t$ [s]", r"Velocity [mm/s]")
    ax.set_title("Volume-averaged fluid velocity in solid region")
    save(fig, outdir, "fluid_velocity.png")


def plot_flow_stats(d, outdir):
    fig, axes = make_fig(2, 1)
    t = d["t[s]"]

    ax0 = axes[0, 0]
    ax0.plot(t, d["maxCFL"], color="#333333", linewidth=1.0)
    ax0.axhline(0.20, color="#d62728", ls="--", lw=0.8, label="CFL limit (0.20)")
    format_ax(ax0, "", r"max $|u|_{\mathrm{lat}}$")
    ax0.set_title("Lattice velocity (CFL indicator)")

    ax1 = axes[1, 0]
    ax1.plot(t, d["avgRho"], color="#333333", linewidth=1.0)
    ax1.axhline(1.0, color="#888888", ls=":", lw=0.6)
    format_ax(ax1, r"$t$ [s]", r"$\langle\rho\rangle_{\mathrm{lat}}$", legend=False)
    ax1.set_title("Average lattice density")

    fig.subplots_adjust(hspace=0.45)
    save(fig, outdir, "flow_stats.png")


def plot_solid_area(d, outdir):
    fig, axes = make_fig(1, 1)
    ax = axes[0, 0]
    t = d["t[s]"]
    ax.plot(t, d["Vsolid[m^2]"] * 1e6, color="#333333", linewidth=1.0)
    format_ax(ax, r"$t$ [s]", r"Solid area [mm$^2$]", legend=False)
    ax.set_title("Penalized solid area (2D)")
    save(fig, outdir, "solid_area.png")


# ============================================================================
# Main
# ============================================================================

def main():
    # Find dump file
    candidates = ["./tmp/fish_dump_2d.txt", "fish_dump_2d.txt"]
    dump_path = None
    for c in candidates:
        if os.path.isfile(c):
            dump_path = c
            break
    if dump_path is None:
        print("[postprocess] ERROR: fish_dump_2d.txt not found in ./tmp/ or ./")
        sys.exit(1)

    print(f"[postprocess] Reading {dump_path}")
    d, header = load_data(dump_path)
    nrows = len(d["t[s]"])
    print(f"[postprocess] {nrows} data points, {len(header)} columns")
    print(f"[postprocess] Time range: {d['t[s]'][0]:.6f} – {d['t[s]'][-1]:.6f} s")

    outdir = "./tmp/plots"
    os.makedirs(outdir, exist_ok=True)
    print(f"[postprocess] Output directory: {outdir}")

    plot_forces(d, outdir)
    plot_torque(d, outdir)
    plot_position(d, outdir)
    plot_velocity(d, outdir)
    plot_angle(d, outdir)
    plot_angular_velocity(d, outdir)
    plot_fluid_velocity(d, outdir)
    plot_flow_stats(d, outdir)
    plot_solid_area(d, outdir)

    print(f"[postprocess] Done — {9} figures saved to {outdir}/")


if __name__ == "__main__":
    main()
