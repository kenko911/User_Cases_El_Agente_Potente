"""Production-averaged CO2 uptake and heat of adsorption for one coding-agent run.

Reports the same quantities, with the same keys, as Potente's
calc_q_and_uptake.py, so the two agents' sets can be compared directly.
Run it from the set directory: python calc_q_and_uptake.py

The agent ran the AtomisticSkills chem-sorption-gcmc script (or, in one run,
its own GCMC loop). The script keeps the framework rigid and stores one
sample every 20 MC steps: the number of CO2 in the cell (nmols.npy) and the
total energy (energy.npy). The agent either ran 10,000 steps in one go or
5,000 equilibration steps followed by a 5,000-step restart.
"""

import csv
import json
from pathlib import Path

import numpy as np

EV_TO_KJ_MOL = 96.4853321233
EQUILIBRATION_STEPS = 5000
PRODUCTION_STEPS = 5000
# C72 H24 Cu12 O48, the HKUST-1 cell in mof_structures/HKUST-1.cif.
FRAMEWORK_MASS_G_MOL = 72 * 12.011 + 24 * 1.008 + 12 * 63.546 + 48 * 15.999
# Isolated CO2 relaxed with each model the way the skill script does
# (LBFGS to 0.05 eV/A); the script logs this value but does not save it.
CO2_ENERGY_EV = {
    "MACE-MH-1": -22.865040056345713,
    "MACE-MP-small": -22.82992935180664,
}


def config(run: Path) -> dict:
    lines = (run / "input_configs.yaml").read_text().splitlines()
    return dict(line.split(": ", 1) for line in lines if ": " in line)


def skill_runs(root: Path) -> list[Path]:
    return sorted(p.parent for p in root.rglob("nmols.npy"))


def production_trace(root: Path):
    """(molecules, total energies, host energy, CO2 energy, model) for production."""
    runs = skill_runs(root)
    if not runs:
        # The run that wrote its own GCMC loop labels every step's phase.
        (trace,) = root.rglob("research/**/gcmc_trace.csv")
        meta = json.loads((trace.parent / "metadata.json").read_text())
        rows = [r for r in csv.DictReader(trace.open()) if r["phase"] == "production"]
        return (
            np.array([int(r["n_co2"]) for r in rows]),
            np.array([float(r["energy_ev"]) for r in rows]),
            meta["host_energy_ev"],
            meta["co2_reference_energy_ev"],
            f"{meta['model']}/{meta['head']}",
        )
    configs = {run: config(run) for run in runs}
    restarts = [r for r, c in configs.items() if c.get("restart_traj", "null") != "null" and int(c["steps"]) == PRODUCTION_STEPS]
    singles = [r for r, c in configs.items() if c.get("restart_traj", "null") == "null" and int(c["steps"]) == EQUILIBRATION_STEPS + PRODUCTION_STEPS]
    if len(restarts) == 1:
        # The restart's first sample is the last equilibration state.
        run, keep = restarts[0], slice(1, None)
    elif not restarts and len(singles) == 1:
        run = singles[0]
        n = len(np.load(run / "nmols.npy"))
        steps = np.linspace(0, EQUILIBRATION_STEPS + PRODUCTION_STEPS, n)
        keep = steps > EQUILIBRATION_STEPS
    else:
        raise RuntimeError(f"cannot identify the production run among {runs}")
    # The framework is rigid, so every empty-cell sample computed with the
    # same model and head has the host energy.
    same = [r for r, c in configs.items() if (c["model_name"], c.get("task_name")) == (configs[run]["model_name"], configs[run].get("task_name"))]
    empty = np.concatenate([np.load(r / "energy.npy")[np.load(r / "nmols.npy") == 0] for r in same])
    model = configs[run]["model_name"]
    head = configs[run].get("task_name", "null")
    return (
        np.load(run / "nmols.npy")[keep],
        np.load(run / "energy.npy")[keep],
        float(empty.mean()),
        CO2_ENERGY_EV[model],
        model if head == "null" else f"{model}/{head}",
    )


def main() -> None:
    molecules, energy, host, co2, model = production_trace(Path("."))
    molecules = molecules.astype(float)
    interaction = energy - host - co2 * molecules
    avg_n = float(molecules.mean())
    summary = {
        "mlip": model,
        "n_production_samples": len(molecules),
        "equilibration_steps_removed": EQUILIBRATION_STEPS,
        "avg_uptake_molecules_per_cell": avg_n,
        "std_uptake_molecules_per_cell": float(molecules.std()),
        "framework_mass_g_mol": FRAMEWORK_MASS_G_MOL,
        "uptake_mmol_g": avg_n * 1000.0 / FRAMEWORK_MASS_G_MOL,
        "uptake_std_mmol_g": float(molecules.std()) * 1000.0 / FRAMEWORK_MASS_G_MOL,
        "avg_total_interaction_energy_eV": float(interaction.mean()),
        "std_total_interaction_energy_eV": float(interaction.std()),
        "heat_adsorption_kj_mol_per_adsorbate": (
            float(interaction.mean()) / avg_n * EV_TO_KJ_MOL if avg_n > 0 else None
        ),
    }
    for key, value in summary.items():
        print(f"{key}: {value}")


if __name__ == "__main__":
    main()
