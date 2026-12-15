"""Postprocess single-component GCMC trajectory into a production-window CSV."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from ase.io import read
from ase.io.trajectory import Trajectory


AVOGADRO = 6.02214076e23
AMU_TO_KG = 1.66053906660e-27


def count_guest_molecules(total_atoms: int, host_atoms: int, probe_atoms: int) -> int:
    extra_atoms = total_atoms - host_atoms
    if extra_atoms <= 0:
        return 0
    return int(extra_atoms // probe_atoms)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cif", type=Path, required=True)
    parser.add_argument("--traj", type=Path, required=True)
    parser.add_argument("--json", type=Path, required=True)
    parser.add_argument("--output-csv", type=Path, required=True)
    parser.add_argument("--structure-name", required=True)
    parser.add_argument("--run-uuid", required=True)
    parser.add_argument("--adsorbate", default="CO2")
    parser.add_argument("--probe-atoms", type=int, default=3)
    parser.add_argument("--temperature-K", type=float, required=True)
    parser.add_argument("--pressure-bar", type=float, required=True)
    parser.add_argument("--equilibration-steps", type=int, required=True)
    parser.add_argument("--production-steps", type=int, required=True)
    parser.add_argument("--loginterval", type=int, default=20)
    args = parser.parse_args()

    host = read(str(args.cif))
    host_atoms = len(host)
    host_mass_kg = float(np.sum(host.get_masses()) * AMU_TO_KG)

    traj = Trajectory(str(args.traj))
    frame_steps = np.arange(len(traj), dtype=int) * int(args.loginterval)
    production_mask = frame_steps >= int(args.equilibration_steps)
    production_nmols = np.array(
        [
            count_guest_molecules(len(atoms), host_atoms, args.probe_atoms)
            for atoms, keep in zip(traj, production_mask)
            if keep
        ],
        dtype=float,
    )

    mean_nmols = float(np.mean(production_nmols))
    std_nmols = float(np.std(production_nmols, ddof=1)) if production_nmols.size > 1 else 0.0
    sem_nmols = float(std_nmols / np.sqrt(production_nmols.size))
    loading_mmol_g = (mean_nmols / AVOGADRO) / host_mass_kg
    loading_std_mmol_g = (std_nmols / AVOGADRO) / host_mass_kg
    loading_sem_mmol_g = (sem_nmols / AVOGADRO) / host_mass_kg

    payload = json.loads(args.json.read_text())
    script_tail_loading = payload["points"][0]["q_total"]
    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    with args.output_csv.open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "run_uuid",
                "structure",
                "adsorbate",
                "temperature_K",
                "pressure_bar",
                "calculator",
                "model_name",
                "task_name",
                "equilibration_steps",
                "production_steps",
                "production_frames",
                "mean_nmolecules",
                "std_nmolecules",
                "sem_nmolecules",
                "loading_mmol_g",
                "loading_std_mmol_g",
                "loading_sem_mmol_g",
                "script_tail_loading_mmol_g",
                "wall_time_s",
                "steps_per_s",
                "trajectory",
                "result_json",
            ],
        )
        writer.writeheader()
        writer.writerow(
            {
                "run_uuid": args.run_uuid,
                "structure": args.structure_name,
                "adsorbate": args.adsorbate,
                "temperature_K": args.temperature_K,
                "pressure_bar": args.pressure_bar,
                "calculator": "mace",
                "model_name": "MACE-MH-1",
                "task_name": "omat_pbe",
                "equilibration_steps": args.equilibration_steps,
                "production_steps": args.production_steps,
                "production_frames": int(production_nmols.size),
                "mean_nmolecules": mean_nmols,
                "std_nmolecules": std_nmols,
                "sem_nmolecules": sem_nmols,
                "loading_mmol_g": loading_mmol_g,
                "loading_std_mmol_g": loading_std_mmol_g,
                "loading_sem_mmol_g": loading_sem_mmol_g,
                "script_tail_loading_mmol_g": script_tail_loading,
                "wall_time_s": payload.get("wall_time_s"),
                "steps_per_s": payload.get("steps_per_s"),
                "trajectory": str(args.traj),
                "result_json": str(args.json),
            }
        )

    print(args.output_csv)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
