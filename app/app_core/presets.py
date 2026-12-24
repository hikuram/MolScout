"""Submit defaults and the ordered step tokens shared by all job views."""
from __future__ import annotations

from collections.abc import Mapping

# Persisted workflow names and CLI arguments stay stable across label changes.
STEP_FIELDS = {
    "initial_path": "Path",
    "ts_opt": "TS Opt",
    "irc": "IRC",
    "vib": "Vib",
    "refine": "Refine",
}
STEP_CODES = dict(zip(STEP_FIELDS, "ITRVE"))
DEFAULT_PRESET = "Lite workflow"
PRESETS = {
    # internal name: (short label, enabled steps, input mode, help)
    "Path only": ("Path only", "I", "reactant_product",
                  "Run the initial path search without TS optimization or IRC."),
    "Lite workflow": ("Standard", "ITRV", "reactant_product",
                      "Run path search, TS optimization, IRC, VIB, and final plots."),
    "Full workflow": ("Full", "ITRVE", "reactant_product",
                      "Run path search, TS optimization, IRC, VIB, energy refinement (DFT), and final plots."),
    "TS Opt": ("TS Opt", "T", "single_input",
               "Optimize a transition state from a supplied structure or trajectory."),
    "IRC workflow only": ("TS Opt + IRC", "TR", "single_input",
                          "Run TS optimization and IRC from an existing trajectory or coordinate file."),
    "IRC": ("IRC", "R", "single_input",
            "Run IRC from one optimized transition state without reoptimizing it."),
    "VIB workflow only": ("Vib", "V", "single_input",
                          "Run vibrational analysis from an existing trajectory or coordinate file."),
    "Figure refresh only": ("Replot", "", "single_input_with_result",
                            "Regenerate figures from an existing trajectory and result CSV."),
}
PRESET_STEPS = {
    name: {key: code in enabled for key, code in STEP_CODES.items()}
    for name, (_, enabled, _, _) in PRESETS.items()
}
SPECIAL = {"Single-point Evaluation": "SPC", "Energy Refinement": "ER", "Figure refresh only": "FIG"}


def step_tokens(job: Mapping) -> list[str]:
    """Prefer the submitted switches, including manual edits, over preset defaults."""
    name = str(job.get("workflow") or job.get("name") or "-")
    if name in SPECIAL:
        return [SPECIAL[name]]
    config = job.get("config_overrides") or {}
    cat = name == "Concatenation & Batch" or config.get("INIT_PATH_METHOD", job.get("init_path_method")) == "CAT"
    steps = job.get("workflow_steps")
    if not isinstance(steps, Mapping) or not steps:
        flags = ("INIT_PATH_SEARCH_ON", "TSOPT_ON", "IRC_ON", "VIB_ON", "REFINE_ENERGY_ON")
        steps = dict(PRESET_STEPS.get(name, {}))
        steps.update({key: config[flag] for key, flag in zip(STEP_FIELDS, flags) if flag in config})
    if cat:
        return ["CAT", "V" if steps.get("vib") else "-", "E" if steps.get("refine") else "-"]
    if not steps:
        return [name]
    return [code if steps.get(key) else "-" for key, code in STEP_CODES.items()]
