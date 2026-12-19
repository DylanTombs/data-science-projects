"""Compare two drivers over one lap with FastF1: speed traces, gap, track map."""
import argparse
import logging
from pathlib import Path

import fastf1
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap, Normalize

BG, FG, GRID = "#0d0d0d", "#e8e8e8", "#262626"
COLOURS = ["#27F4D2", "#ff5a5f"]  # driver A, driver B
SPEED_CMAP = LinearSegmentedColormap.from_list(
    "speed", ["#3b1f9e", "#2a6df4", "#18c8c8", "#7ee04a", "#ffd21f", "#ff7a1a", "#ff2d3d"]
)
plt.rcParams.update({
    "figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG,
    "text.color": FG, "axes.labelcolor": "#bbb", "xtick.color": "#bbb", "ytick.color": "#bbb",
    "axes.edgecolor": "#555", "font.family": ["Helvetica Neue", "Helvetica", "DejaVu Sans"],
})


def fmt(seconds):
    m, s = divmod(seconds, 60)
    return f"{int(m)}:{s:06.3f}"


def pick_lap(session, driver, which):
    laps = session.laps.pick_drivers(driver)
    if laps.empty:
        raise SystemExit(f"No laps for {driver} in this session.")
    if which == "fastest":
        return laps.pick_fastest()
    lap = laps[laps["LapNumber"] == int(which)]
    if lap.empty or lap.iloc[0]["LapTime"] != lap.iloc[0]["LapTime"]:
        raise SystemExit(f"{driver} has no timed lap {which}.")
    return lap.iloc[0]


def lap_trace(lap, grid):
    """Telemetry for one lap, resampled onto a shared distance grid (metres)."""
    tel = lap.get_telemetry().add_distance()
    d = tel["Distance"].to_numpy()
    t = (tel["Time"] - tel["Time"].iloc[0]).dt.total_seconds().to_numpy()
    out = {"d": d, "t": t, "x": tel["X"].to_numpy(), "y": tel["Y"].to_numpy(), "speed": tel["Speed"].to_numpy()}
    out["speed_g"] = np.interp(grid, d, out["speed"])
    out["t_g"] = np.interp(grid, d, t)
    return out


def style(ax):
    for k in ("top", "right"):
        ax.spines[k].set_visible(False)
    ax.grid(axis="y", color=GRID, lw=1)
    ax.tick_params(length=0)


def plot_traces(path, title, drivers, tr, grid, gap):
    fig, (ax, ax2) = plt.subplots(2, 1, figsize=(12, 7.5), sharex=True, height_ratios=[3, 1.4])
    for drv, col, lw in zip(drivers, COLOURS, (3.2, 1.8)):
        ax.plot(grid, tr[drv]["speed_g"], color=col, lw=lw, label=drv)
    ax.set_ylabel("Speed (km/h)")
    ax.legend(frameon=False, loc="lower right", ncol=2)
    ax2.plot(grid, gap, color="#ffd21f", lw=2)
    ax2.axhline(0, color="#555", lw=1)
    ax2.fill_between(grid, gap, 0, where=gap > 0, color=COLOURS[0], alpha=0.18, lw=0)
    ax2.fill_between(grid, gap, 0, where=gap < 0, color=COLOURS[1], alpha=0.18, lw=0)
    ax2.set_ylabel(f"Gap to {drivers[0]} (s)")
    ax2.set_xlabel("Distance (m)")
    ax2.set_xlim(0, grid[-1])
    for a in (ax, ax2):
        style(a)
    fig.suptitle(title, x=0.07, ha="left", fontsize=15, weight="bold")
    ax2.text(0.995, 0.06, f"above 0: {drivers[0]} ahead", transform=ax2.transAxes, ha="right", fontsize=9, color="#999")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_map(path, title, driver, tr):
    """Track map coloured by speed, for one driver."""
    fig, ax = plt.subplots(figsize=(7, 8))
    x, y, s = tr[driver]["x"], tr[driver]["y"], tr[driver]["speed"]
    pts = np.column_stack([x, y])
    seg = np.stack([pts[:-1], pts[1:]], axis=1)
    norm = Normalize(60, s.max())
    lc = LineCollection(seg, cmap=SPEED_CMAP, norm=norm, linewidth=6, capstyle="round")
    lc.set_array((s[:-1] + s[1:]) / 2)
    ax.add_collection(lc)
    ax.plot(x[0], y[0], "o", color="white", ms=7)
    ax.set_xlim(x.min() - 400, x.max() + 400)
    ax.set_ylim(y.min() - 400, y.max() + 400)
    ax.set_aspect("equal")
    ax.axis("off")
    cb = fig.colorbar(plt.cm.ScalarMappable(norm, SPEED_CMAP), ax=ax, fraction=0.04, pad=0.02)
    cb.set_label("Speed (km/h)")
    cb.outline.set_visible(False)
    cb.ax.tick_params(length=0)
    fig.suptitle(f"{title}\n{driver}, white dot = start/finish", x=0.06, ha="left", fontsize=12, weight="bold")
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("year", type=int)
    p.add_argument("event", help='round number or name, e.g. 12 or "Abu Dhabi"')
    p.add_argument("session", help="R, Q, S, FP1, FP2, FP3, SQ ...")
    p.add_argument("driver_a", help="three-letter code, e.g. VER")
    p.add_argument("driver_b", help="three-letter code, e.g. HAM")
    p.add_argument("--lap", default="fastest", help='"fastest" (default) or a lap number, used for both drivers')
    p.add_argument("--out", default="out")
    a = p.parse_args()

    Path("data").mkdir(exist_ok=True)
    out = Path(a.out)
    out.mkdir(exist_ok=True)
    fastf1.Cache.configure(cache_dir="data")
    fastf1.set_log_level(logging.WARNING)

    event = int(a.event) if a.event.isdigit() else a.event
    session = fastf1.get_session(a.year, event, a.session)
    session.load(weather=False, messages=False)
    drivers = [a.driver_a.upper(), a.driver_b.upper()]
    try:
        session.laps
    except Exception:
        raise SystemExit(
            "Could not load that session. Recent seasons may need a free F1 account: "
            "set F1_USERNAME and F1_PASSWORD (see the FastF1 docs). 2018-2022 works without."
        )
    laps = {d: pick_lap(session, d, a.lap) for d in drivers}

    length = min(laps[d].get_telemetry().add_distance()["Distance"].iloc[-1] for d in drivers)
    grid = np.linspace(0, length, 1000)
    tr = {d: lap_trace(laps[d], grid) for d in drivers}
    gap = tr[drivers[1]]["t_g"] - tr[drivers[0]]["t_g"]  # >0: driver A is ahead

    name = session.event["EventName"]
    tag = "fastest" if a.lap == "fastest" else f"lap{a.lap}"
    title = f"{a.year} {name} {session.name}: {drivers[0]} vs {drivers[1]} ({'fastest lap' if a.lap == 'fastest' else 'lap ' + a.lap})"
    stem = f"{a.year}_{name.replace(' ', '')}_{a.session.upper()}_{drivers[0]}-{drivers[1]}_{tag}"
    plot_traces(out / f"{stem}_traces.png", title, drivers, tr, grid, gap)
    plot_map(out / f"{stem}_map.png", title, drivers[0], tr)

    print(title)
    for d in drivers:
        lap = laps[d]
        print(f"  {d}: lap {int(lap['LapNumber'])}  {fmt(lap['LapTime'].total_seconds())}  {lap['Compound']}  top speed {tr[d]['speed'].max():.0f} km/h")
    diff = laps[drivers[1]]["LapTime"].total_seconds() - laps[drivers[0]]["LapTime"].total_seconds()
    quicker = drivers[0] if diff > 0 else drivers[1]
    print(f"  {quicker} quicker by {abs(diff):.3f} s")
    # biggest change in gap over a 500 m window
    w = int(500 / (length / len(grid)))
    dg = gap[w:] - gap[:-w]
    i = dg.argmax(), dg.argmin()
    for k, drv in zip(i, drivers):
        print(f"  {drv}'s biggest gain: {abs(dg[k]):.3f} s between {grid[k]:.0f} m and {grid[k + w]:.0f} m")
    print(f"Saved to {out}/")


if __name__ == "__main__":
    main()
