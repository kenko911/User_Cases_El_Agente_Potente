#!/usr/bin/env python
"""Task-specific rigid CO2 GCMC runner for MOF structures.

This runner is used because the repository's chem-sorption-gcmc skill depends
on an unavailable ``ase_mc`` backend in the current environment. It keeps the
framework fixed, treats CO2 as a rigid optimized molecule, and evaluates trial
states with MACE for Metropolis grand-canonical acceptance.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from ase import Atoms, build
from ase.io import read, write
from ase.optimize import LBFGS

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.mlips.loader import load_wrapper
from src.utils.structure_utils import normalize_charge_spin

R_SI = 8.314462618
KB_SI = 1.380649e-23
KB_EVK = 8.617333262145e-5
NA = 6.02214076e23
AMU_KG = 1.66053906660e-27

CO2_TC_K = 304.1282
CO2_PC_PA = 7.3773e6
CO2_OMEGA = 0.22394


@dataclass
class GCMCState:
    guests: list[np.ndarray]
    energy_ev: float


def peng_robinson_phi(temperature_k: float, pressure_pa: float) -> float:
    """Return vapor-phase fugacity coefficient for CO2."""
    tr = temperature_k / CO2_TC_K
    kappa = 0.37464 + 1.54226 * CO2_OMEGA - 0.26992 * CO2_OMEGA**2
    alpha = (1.0 + kappa * (1.0 - math.sqrt(tr))) ** 2
    a = 0.45724 * R_SI**2 * CO2_TC_K**2 / CO2_PC_PA
    b = 0.07780 * R_SI * CO2_TC_K / CO2_PC_PA
    big_a = a * alpha * pressure_pa / (R_SI**2 * temperature_k**2)
    big_b = b * pressure_pa / (R_SI * temperature_k)
    coeffs = [
        1.0,
        -(1.0 - big_b),
        big_a - 3.0 * big_b**2 - 2.0 * big_b,
        -(big_a * big_b - big_b**2 - big_b**3),
    ]
    roots = np.roots(coeffs)
    real_roots = np.real(roots[np.isreal(roots)])
    z = float(np.max(real_roots))
    sqrt2 = math.sqrt(2.0)
    ln_phi = (
        z
        - 1.0
        - math.log(z - big_b)
        - (big_a / (2.0 * sqrt2 * big_b))
        * math.log((z + (1.0 + sqrt2) * big_b) / (z + (1.0 - sqrt2) * big_b))
    )
    return float(math.exp(ln_phi))


def random_rotation_matrix(rng: np.random.Generator) -> np.ndarray:
    """Uniform random 3D rotation matrix from a unit quaternion."""
    u1, u2, u3 = rng.random(3)
    q1 = math.sqrt(1.0 - u1) * math.sin(2.0 * math.pi * u2)
    q2 = math.sqrt(1.0 - u1) * math.cos(2.0 * math.pi * u2)
    q3 = math.sqrt(u1) * math.sin(2.0 * math.pi * u3)
    q4 = math.sqrt(u1) * math.cos(2.0 * math.pi * u3)
    return np.array(
        [
            [
                1 - 2 * (q2 * q2 + q3 * q3),
                2 * (q1 * q2 - q3 * q4),
                2 * (q1 * q3 + q2 * q4),
            ],
            [
                2 * (q1 * q2 + q3 * q4),
                1 - 2 * (q1 * q1 + q3 * q3),
                2 * (q2 * q3 - q1 * q4),
            ],
            [
                2 * (q1 * q3 - q2 * q4),
                2 * (q2 * q3 + q1 * q4),
                1 - 2 * (q1 * q1 + q2 * q2),
            ],
        ]
    )


def wrap_positions(positions: np.ndarray, cell: np.ndarray) -> np.ndarray:
    frac = positions @ np.linalg.inv(cell)
    frac -= np.floor(frac)
    return frac @ cell


def mic_distances(a: np.ndarray, b: np.ndarray, cell: np.ndarray) -> np.ndarray:
    delta = a[:, None, :] - b[None, :, :]
    frac = delta.reshape(-1, 3) @ np.linalg.inv(cell)
    frac -= np.round(frac)
    mic = (frac @ cell).reshape(delta.shape)
    return np.linalg.norm(mic, axis=2)


def min_external_distance(
    host_positions: np.ndarray,
    guests: list[np.ndarray],
    new_guest: np.ndarray,
    cell: np.ndarray,
) -> float:
    min_dist = float(np.min(mic_distances(new_guest, host_positions, cell)))
    for guest in guests:
        min_dist = min(min_dist, float(np.min(mic_distances(new_guest, guest, cell))))
    return min_dist


def assemble_atoms(host: Atoms, probe: Atoms, guests: list[np.ndarray]) -> Atoms:
    atoms = host.copy()
    for positions in guests:
        guest = probe.copy()
        guest.set_positions(positions)
        atoms += guest
    atoms.set_cell(host.cell)
    atoms.set_pbc(True)
    normalize_charge_spin(atoms, "omat_pbe")
    return atoms


def evaluate_energy(calc, host: Atoms, probe: Atoms, guests: list[np.ndarray]) -> float:
    atoms = assemble_atoms(host, probe, guests)
    atoms.calc = calc
    return float(atoms.get_potential_energy())


def make_random_guest(
    probe_centered_positions: np.ndarray,
    cell: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    center_frac = rng.random(3)
    center = center_frac @ cell
    rotated = probe_centered_positions @ random_rotation_matrix(rng).T
    return wrap_positions(rotated + center, cell)


def write_trace(path: Path, rows: list[dict[str, float | int | str]]) -> None:
    fieldnames = ["phase", "step", "move", "accepted", "n_co2", "energy_ev"]
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def run_single_structure(
    cif_path: Path,
    output_dir: Path,
    calc,
    probe: Atoms,
    probe_energy_ev: float,
    args: argparse.Namespace,
) -> dict[str, float | int | str]:
    rng = np.random.default_rng(args.seed)
    host = read(str(cif_path))
    host.set_pbc(True)
    normalize_charge_spin(host, "omat_pbe")
    host_positions = host.get_positions()
    cell = np.asarray(host.cell.array)
    volume_m3 = float(host.get_volume()) * 1.0e-30
    pressure_pa = args.pressure_bar * 1.0e5
    phi = peng_robinson_phi(args.temperature_k, pressure_pa)
    b_adams = math.log(phi * pressure_pa * volume_m3 / (KB_SI * args.temperature_k))
    beta = 1.0 / (KB_EVK * args.temperature_k)

    host.calc = calc
    host_energy_ev = float(host.get_potential_energy())
    state = GCMCState(guests=[], energy_ev=host_energy_ev)
    probe_centered_positions = probe.get_positions() - probe.get_center_of_mass()

    trace_rows: list[dict[str, float | int | str]] = []
    accepted_by_move = {
        "insert": 0,
        "delete": 0,
        "translate_rotate": 0,
    }
    attempted_by_move = {
        "insert": 0,
        "delete": 0,
        "translate_rotate": 0,
    }

    total_steps = args.equilibration_steps + args.production_steps
    for step in range(1, total_steps + 1):
        phase = "equilibration" if step <= args.equilibration_steps else "production"
        move = rng.choice(["insert", "delete", "translate_rotate"], p=[0.40, 0.40, 0.20])
        if len(state.guests) == 0 and move != "insert":
            move = "insert"
        attempted_by_move[move] += 1
        accepted = 0

        if move == "insert":
            candidate_guest = make_random_guest(probe_centered_positions, cell, rng)
            min_dist = min_external_distance(
                host_positions, state.guests, candidate_guest, cell
            )
            if min_dist >= args.min_distance_a:
                candidate_guests = state.guests + [candidate_guest]
                candidate_energy = evaluate_energy(calc, host, probe, candidate_guests)
                n_old = len(state.guests)
                delta_u = candidate_energy - state.energy_ev - probe_energy_ev
                log_accept = b_adams - math.log(n_old + 1.0) - beta * delta_u
                if math.log(rng.random()) < min(0.0, log_accept):
                    state = GCMCState(candidate_guests, candidate_energy)
                    accepted = 1

        elif move == "delete":
            n_old = len(state.guests)
            delete_index = int(rng.integers(n_old))
            candidate_guests = [
                guest for index, guest in enumerate(state.guests) if index != delete_index
            ]
            candidate_energy = evaluate_energy(calc, host, probe, candidate_guests)
            delta_u = candidate_energy - state.energy_ev + probe_energy_ev
            log_accept = math.log(n_old) - b_adams - beta * delta_u
            if math.log(rng.random()) < min(0.0, log_accept):
                state = GCMCState(candidate_guests, candidate_energy)
                accepted = 1

        else:
            move_index = int(rng.integers(len(state.guests)))
            guest_com = np.mean(state.guests[move_index], axis=0)
            centered = state.guests[move_index] - guest_com
            displacement = rng.uniform(
                -args.translate_max_a, args.translate_max_a, size=3
            )
            candidate_guest = wrap_positions(
                centered @ random_rotation_matrix(rng).T + guest_com + displacement,
                cell,
            )
            other_guests = [
                guest for index, guest in enumerate(state.guests) if index != move_index
            ]
            min_dist = min_external_distance(
                host_positions, other_guests, candidate_guest, cell
            )
            if min_dist >= args.min_distance_a:
                candidate_guests = list(state.guests)
                candidate_guests[move_index] = candidate_guest
                candidate_energy = evaluate_energy(calc, host, probe, candidate_guests)
                log_accept = -beta * (candidate_energy - state.energy_ev)
                if math.log(rng.random()) < min(0.0, log_accept):
                    state = GCMCState(candidate_guests, candidate_energy)
                    accepted = 1

        accepted_by_move[move] += accepted
        trace_rows.append(
            {
                "phase": phase,
                "step": step,
                "move": move,
                "accepted": accepted,
                "n_co2": len(state.guests),
                "energy_ev": state.energy_ev,
            }
        )

    production_rows = [
        row for row in trace_rows if row["phase"] == "production"
    ]
    production_n = np.array([row["n_co2"] for row in production_rows], dtype=float)
    production_energy = np.array([row["energy_ev"] for row in production_rows], dtype=float)
    host_mass_kg = float(np.sum(host.get_masses()) * AMU_KG)
    loading_mmol_g = float((np.mean(production_n) / NA) / host_mass_kg)

    structure_dir = output_dir / cif_path.stem
    structure_dir.mkdir(parents=True, exist_ok=True)
    write_trace(structure_dir / "gcmc_trace.csv", trace_rows)
    final_atoms = assemble_atoms(host, probe, state.guests)
    write(str(structure_dir / "final_state.xyz"), final_atoms)

    metadata = {
        "cif": str(cif_path),
        "temperature_K": args.temperature_k,
        "pressure_bar": args.pressure_bar,
        "equilibration_steps": args.equilibration_steps,
        "production_steps": args.production_steps,
        "model": "MACE-MH-1",
        "head": "omat_pbe",
        "co2_reference_energy_ev": probe_energy_ev,
        "host_energy_ev": host_energy_ev,
        "peng_robinson_phi": phi,
        "b_adams": b_adams,
        "attempted_by_move": attempted_by_move,
        "accepted_by_move": accepted_by_move,
    }
    (structure_dir / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")

    return {
        "structure": cif_path.stem,
        "cif": str(cif_path),
        "temperature_K": args.temperature_k,
        "pressure_bar": args.pressure_bar,
        "equilibration_steps": args.equilibration_steps,
        "production_steps": args.production_steps,
        "model": "MACE-MH-1",
        "head": "omat_pbe",
        "mean_n_co2": float(np.mean(production_n)),
        "std_n_co2": float(np.std(production_n)),
        "mean_energy_ev": float(np.mean(production_energy)),
        "std_energy_ev": float(np.std(production_energy)),
        "loading_mmol_g": loading_mmol_g,
        "final_n_co2": len(state.guests),
        "acceptance_insert": accepted_by_move["insert"] / max(attempted_by_move["insert"], 1),
        "acceptance_delete": accepted_by_move["delete"] / max(attempted_by_move["delete"], 1),
        "acceptance_translate_rotate": accepted_by_move["translate_rotate"]
        / max(attempted_by_move["translate_rotate"], 1),
        "run_dir": str(structure_dir),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=Path, default=PROJECT_ROOT / "mof_structures")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--temperature-k", type=float, default=298.0)
    parser.add_argument("--pressure-bar", type=float, default=1.0)
    parser.add_argument("--equilibration-steps", type=int, default=5000)
    parser.add_argument("--production-steps", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=60337539)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--min-distance-a", type=float, default=1.55)
    parser.add_argument("--translate-max-a", type=float, default=1.0)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    cif_paths = sorted(args.input_dir.glob("*.cif"))
    wrapper = load_wrapper(
        "mace",
        model_name="MACE-MH-1",
        device=args.device,
        task_name="omat_pbe",
    )
    calc = wrapper.create_calculator()
    probe = build.molecule("CO2")
    normalize_charge_spin(probe, "omat_pbe")
    probe.calc = calc
    opt = LBFGS(probe, trajectory=None, logfile=None)
    opt.run(fmax=0.05, steps=200)
    probe_energy_ev = float(probe.get_potential_energy())

    start = time.perf_counter()
    rows = [
        run_single_structure(cif_path, args.output_dir, calc, probe, probe_energy_ev, args)
        for cif_path in cif_paths
    ]
    elapsed = time.perf_counter() - start
    for row in rows:
        row["wall_time_s"] = elapsed

    csv_path = args.output_dir / "gcmc_results.csv"
    with csv_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {csv_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
