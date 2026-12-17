"""Energy profiles of the retained frames and their stationary-point labels."""
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator

INK, TEAL, RUST = "#17344b", "#00776d", "#af4723"


def draw_chain(data, relative, out, suffix):
    points = data["stationary_points"]
    for levels, name, title in ((False, "irc_profile", "IRC profile"),
                                (True, "irc_levels", "Stationary points")):
        fig = Figure(figsize=(max(7.5, 1.28*len(points)), 4.65), layout="constrained")
        ax = fig.subplots()
        for edge in ("right", "top"):
            ax.spines[edge].set_visible(False)
        ax.spines["bottom"].set_color("#b3c2c9")
        ax.spines["left"].set_visible(False)
        ax.tick_params(length=0, colors=INK, pad=8)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#dfe7ea", linewidth=.75)
        ax.set_title(title, loc="left", color=INK, fontweight="bold", pad=16)
        ax.set_title(data["method"], loc="right", color=TEAL, fontsize=10, pad=16)
        ax.set_ylabel("Relative energy (kcal/mol)", labelpad=12, color=INK)
        if levels:
            ax.set_xticks(range(len(points)), [pt["label"] for pt in points])
            for i, pt in enumerate(points):
                y = pt["relative_kcal"]
                ts = "barrier_kcal" in pt
                color = RUST if ts else TEAL
                ax.plot([i-.26, i+.26], [y, y], color=color, lw=2.7)
                if i and not pt["label"].startswith("R"):
                    ax.plot([i-.26, i-.74], [y, points[i-1]["relative_kcal"]],
                            color="#79929d", lw=1.25, ls="--")
                text = f"{0 if abs(y) < .005 else y:.2f}"
                if ts:
                    text += "\n" + r"$\Delta E^{‡}$ " + f"{pt['barrier_kcal']:.2f}"
                ax.annotate(text, (i, y), xytext=(0, 8 if ts else -8), textcoords="offset points",
                            va="bottom" if ts else "top", ha="center", color=color, fontsize=9)
            ax.set_xlabel("Barriers are relative to the start of each step", color=INK, labelpad=14)
        else:
            ax.set_xlabel("Retained frame (0-based)", color=INK, labelpad=12)
            ax.xaxis.set_major_locator(MaxNLocator(integer=True))
            for seg in data["segments"]:
                idx = range(seg["start"], seg["end"]+1)
                ax.plot(idx, relative[idx], color=TEAL, lw=1.8, marker=".", ms=3)
                k = seg["ts_frame"]
                ax.scatter(k, relative[k], color=RUST, s=33, zorder=3)
                ax.annotate(f"TS{seg['segment']}", (k, relative[k]), xytext=(0, 9),
                            textcoords="offset points", ha="center", color=RUST, fontsize=9)
        ax.margins(y=.26)
        for ext in ("png", "pdf"):
            fig.savefig(out / f"{name}{suffix}.{ext}", dpi=180)
