"""CAT options and results for multi-step IRC trajectories."""
from pathlib import Path

import pandas as pd
import streamlit as st

from app_core.irc_jobs import prepare_chain
from app_core.worker_contract import read_json
from app_ui.i18n import t


def show_plan(plan):
    st.caption(f'{plan["source_frames"]} → {plan["retained_frames"]} frames')
    st.dataframe([{k: seg.get(k) for k in ("segment", "job_id", "artifact", "method", "reversed",
                                            "source_ts", "ts_origin", "start", "ts_frame", "end")}
                  for seg in plan["segments"]], hide_index=True)
    if plan["junctions"]:
        st.dataframe(plan["junctions"], hide_index=True)
    for message in plan["warnings"]:
        st.warning(message)


def chain_controls(session_id, items, draft):
    prefix = f"{session_id}_irc_chain"
    if not st.checkbox(t("Join and thin IRC trajectories"), key=prefix):
        return None
    st.caption(t("Select one complete .traj per step, in reaction order. Retained frames will be recalculated at the selected level."))
    cols = st.columns(2)
    labels = {"auto": "Auto", "forward": "As recorded", "reverse": "Reversed", "none": "All frames",
              "stride": "Every Nth frame", "rmsd": "RMSD", "energy": "Energy change", "either": "RMSD or energy"}
    first = cols[0].selectbox(t("First segment"), ["auto", "forward", "reverse"],
                              format_func=lambda key: t(labels[key]), key=prefix+"_dir")
    thin = cols[1].selectbox(t("Thinning"), ["none", "stride", "rmsd", "energy", "either"],
                             format_func=lambda key: t(labels[key]), key=prefix+"_thin")
    opts = dict(first=first, thin=thin)
    if thin == "stride":
        opts["stride"] = st.number_input(t("Keep every Nth frame"), 1, value=5, key=prefix+"_n")
    if thin in ("rmsd", "either"):
        opts["step_A"] = st.number_input("RMSD [Å]", 0., value=.05, step=.01, key=prefix+"_a")
    if thin in ("energy", "either"):
        opts["step_kcal"] = st.number_input("|ΔE| [kcal/mol]", 0., value=.5, step=.1, key=prefix+"_e")
    cols = st.columns(2)
    opts["join_A"] = cols[0].number_input(t("Junction RMSD limit [Å]"), 0., value=.1, step=.01, key=prefix+"_ja")
    opts["join_kcal"] = cols[1].number_input(t("Junction |ΔE| limit [kcal/mol]"), 0., value=.5, step=.1, key=prefix+"_je")
    selection = ([(draft["parent_job_id"], r["artifact"]) for r in draft["sources"]] if draft else
                 [str(x) if isinstance(x, Path) else getattr(x, "file_id", x.name) for x in items])
    if st.session_state.get(prefix+"_selection") != selection:
        st.session_state[prefix+"_selection"] = selection
        for suffix in ("_ts", "_level"):
            st.session_state.pop(prefix+suffix, None)
    opts["ts_indices"] = st.text_input(t("Original TS indices (0-based, comma separated, blank for automatic)"),
                                       placeholder="12, ,23", key=prefix+"_ts",
                                       help=t("Recorded TS or a unique interior energy maximum. Use the preview to check automatic assignments."))
    if not draft and items and not isinstance(items[0], Path):
        opts["same_level"] = st.checkbox(t("I confirm all uploaded files use the same energy model and settings."),
                                         key=prefix+"_level")
    st.caption(t("Endpoints and TSs are preserved. Unverified junctions retain both endpoints."))
    return opts


def preview_chain(items, draft, settings, charge, mult):
    try:
        _, plan = prepare_chain(items, draft, settings, charge, mult)
        show_plan(plan)
    except Exception as exc:
        st.error(str(exc))


def render_run_data(job):
    root = Path(job["output_dir"])
    tables = []
    for name in ("performance.csv", "performance_refinement.csv"):
        if name == job.get("result_name"):
            name = "molscout_" + name
        path = root / "Tables" / name
        if not path.exists():
            path = root / name
        if path.is_file():
            try:
                table = pd.read_csv(path)
                if {"stage", "force_evaluations", "wall_s"} <= set(table.columns):
                    tables.append(table)
            except (ValueError, OSError) as exc:
                st.warning(str(exc))
    if tables:
        data = pd.concat(tables, ignore_index=True)
        with st.expander(t("Calculation performance")):
            a, b = st.columns(2)
            a.metric(t("Force evaluations"), int(data.force_evaluations.sum()))
            b.metric(t("Measured wall time"), f"{data.wall_s.sum():.2f} s")
            st.dataframe(data, hide_index=True)
            st.caption(t("Counts uncached ASE calculations returning forces. Calculator time is included in stage time."))
    for suffix in ("", "_refined"):
        name = f"irc_chain{suffix}.json"
        try:
            data = read_json(root / "Json" / name) or read_json(root / name)
            if not data:
                continue
            with st.expander(t("IRC diagram") + " · " + data["method"], expanded=not suffix):
                if not suffix:
                    show_plan(data)
                st.caption(t("Electronic energies in kcal/mol. TS labels refer to the source geometries."))
                if data.get("shifted_peaks"):
                    st.warning(t("The highest retained energy differs from the source TS. Check the profile before interpreting barriers."))
                    st.dataframe(data["shifted_peaks"], hide_index=True)
                st.dataframe(data["stationary_points"], hide_index=True)
                for plot in ("irc_levels", "irc_profile"):
                    path = root / f"{plot}{suffix}.png"
                    if path.is_file():
                        st.image(str(path))
        except (KeyError, ValueError, OSError) as exc:
            st.warning(str(exc))
