#!/usr/bin/env python3
"""
Clean plotting utilities for MLFF phase-stability artifacts saved under a
GraphChat workspace run.

This version is intended for a parent directory containing multiple tool-call
folders, for example:

    call_5RHzdDQ4O2EGA6VV07ocr5pw/
    call_fT8MqFubl1AW8O2w4m3WOxsD/
    call_j5jCAMDkNLYpTHL5or1V80AO/
    ...

It recursively discovers every phase_diagram_metadata.json file below the input
directory, keeps the convex hull fixed to support/reference entries, and overlays
generated candidates separately.

Dependencies:
    pip install pandas matplotlib pymatgen scipy
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
import pandas as pd

try:
    from adjustText import adjust_text
except Exception:
    adjust_text = None

from pymatgen.analysis.phase_diagram import PhaseDiagram
from pymatgen.core import Composition
from pymatgen.entries.computed_entries import ComputedEntry


@dataclass(frozen=True)
class PhaseDiagramArtifact:
    artifact_dir: Path
    metadata: dict
    support_df: pd.DataFrame
    candidate_df: pd.DataFrame
    support_entries: list[ComputedEntry]
    phase_diagram: PhaseDiagram


def _read_json(path: Path) -> dict | list:
    with path.open("r") as f:
        return json.load(f)


def _read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    records: list[dict] = []
    with path.open("r") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def discover_phase_diagram_dirs(run_root: str | Path) -> list[Path]:
    """Return all phase-diagram artifact directories below a parent folder."""
    root = Path(run_root).expanduser().resolve()
    if not root.exists():
        raise FileNotFoundError(root)

    if (root / "phase_diagram_metadata.json").exists():
        return [root]

    dirs = sorted(
        path.parent
        for path in root.rglob("phase_diagram_metadata.json")
        if path.parent.is_dir()
    )
    return dirs


def load_phase_diagram_artifact(artifact_dir: str | Path) -> PhaseDiagramArtifact:
    artifact_dir = Path(artifact_dir).expanduser().resolve()

    metadata_path = artifact_dir / "phase_diagram_metadata.json"
    support_csv_path = artifact_dir / "phase_diagram_support_entries.csv"
    entries_json_path = artifact_dir / "phase_diagram_entries.json"
    candidate_csv_path = artifact_dir / "candidate_phase_stability.csv"
    candidate_jsonl_path = artifact_dir / "candidate_phase_stability.jsonl"

    if not metadata_path.exists():
        raise FileNotFoundError(f"Missing {metadata_path}")
    if not entries_json_path.exists():
        raise FileNotFoundError(f"Missing {entries_json_path}")

    metadata = _read_json(metadata_path)
    support_df = pd.read_csv(support_csv_path) if support_csv_path.exists() else pd.DataFrame()

    if candidate_csv_path.exists():
        candidate_df = pd.read_csv(candidate_csv_path)
    else:
        candidate_df = pd.DataFrame(_read_jsonl(candidate_jsonl_path))

    support_entries = [
        ComputedEntry.from_dict(entry_dict)
        for entry_dict in _read_json(entries_json_path)
    ]
    phase_diagram = PhaseDiagram(support_entries)

    return PhaseDiagramArtifact(
        artifact_dir=artifact_dir,
        metadata=metadata,
        support_df=support_df,
        candidate_df=candidate_df,
        support_entries=support_entries,
        phase_diagram=phase_diagram,
    )


def make_candidate_entries(candidate_df: pd.DataFrame) -> list[ComputedEntry]:
    if candidate_df.empty:
        return []

    required = {"chemical_formula", "energy_eV"}
    missing = required - set(candidate_df.columns)
    if missing:
        raise ValueError(f"Candidate dataframe missing columns: {sorted(missing)}")

    entries: list[ComputedEntry] = []
    for _, row in candidate_df.iterrows():
        if pd.isna(row["energy_eV"]):
            continue
        entry_id = row.get("structure_iri")
        entries.append(
            ComputedEntry(
                composition=Composition(str(row["chemical_formula"])),
                energy=float(row["energy_eV"]),
                entry_id=None if pd.isna(entry_id) else str(entry_id),
            )
        )
    return entries


def _pretty_formula(formula: str) -> str:
    """Return a matplotlib mathtext formula such as KGeBr$_3$."""
    formula = Composition(formula).reduced_formula
    out = ""
    for ch in formula:
        if ch.isdigit():
            out += rf"$_{ch}$"
        else:
            out += ch
    return out


def _safe_float(value, default: float = float("nan")) -> float:
    try:
        if pd.isna(value):
            return default
        return float(value)
    except Exception:
        return default


def _formation_energy_per_atom(pd_obj: PhaseDiagram, entry: ComputedEntry) -> float:
    return float(pd_obj.get_form_energy_per_atom(entry))


def _ternary_xy(composition: Composition, elements: list[str]) -> tuple[float, float]:
    """Barycentric-to-Cartesian coordinates for an equilateral ternary diagram."""
    f = [composition.get_atomic_fraction(el) for el in elements]
    total = sum(f)
    if total <= 0:
        return 0.0, 0.0
    f0, f1, f2 = [v / total for v in f]
    x = f1 + 0.5 * f2
    y = (math.sqrt(3.0) / 2.0) * f2
    return float(x), float(y)


def _ternary_fractions(composition: Composition, elements: list[str]) -> tuple[float, float, float]:
    """Return normalized fractions in the chosen ternary element order."""
    f = [composition.get_atomic_fraction(el) for el in elements]
    total = sum(f)
    if total <= 0:
        return 0.0, 0.0, 0.0
    return tuple(float(v / total) for v in f)


def _is_boundary_composition(
    composition: Composition,
    elements: list[str],
    *,
    threshold: float = 0.035,
) -> bool:
    """
    Return True for elemental/binary edge phases and False for interior ternary
    phases. This is useful for clean manuscript-style plots because most label
    collisions occur for clustered ternary support phases near the candidate.
    """
    f0, f1, f2 = _ternary_fractions(composition, elements)
    return min(f0, f1, f2) <= threshold


def _stable_label_offset(composition: Composition, elements: list[str]) -> tuple[int, int, str, str]:
    """
    Simple outward offset in points. Kept as a fallback.
    """
    f0, f1, f2 = _ternary_fractions(composition, elements)
    min_index = min(range(3), key=lambda i: (f0, f1, f2)[i])

    if min_index == 0:
        return 7, 6, "left", "bottom"
    if min_index == 1:
        return -7, 6, "right", "bottom"
    return 4, 8, "left", "bottom"


def _label_bbox(
    x: float,
    y: float,
    label: str,
    *,
    fontsize: int,
    ha: str,
    va: str,
) -> tuple[float, float, float, float]:
    """
    Approximate a text bounding box in ternary data coordinates. This is not a
    renderer-level box, but it is stable and good enough for choosing left/right
    label positions before Matplotlib draws the figure.
    """
    # Tuned for a 7.2 x 6.2 inch ternary figure.
    width = max(0.045, 0.0067 * len(label) * fontsize / 10.0)
    height = 0.030 * fontsize / 10.0

    if ha == "right":
        xmin, xmax = x - width, x
    elif ha == "center":
        xmin, xmax = x - width / 2.0, x + width / 2.0
    else:
        xmin, xmax = x, x + width

    if va == "top":
        ymin, ymax = y - height, y
    elif va == "center":
        ymin, ymax = y - height / 2.0, y + height / 2.0
    else:
        ymin, ymax = y, y + height

    return xmin, xmax, ymin, ymax


def _bbox_overlap_area(
    a: tuple[float, float, float, float],
    b: tuple[float, float, float, float],
) -> float:
    ax0, ax1, ay0, ay1 = a
    bx0, bx1, by0, by1 = b
    dx = max(0.0, min(ax1, bx1) - max(ax0, bx0))
    dy = max(0.0, min(ay1, by1) - max(ay0, by0))
    return dx * dy


def _candidate_label_positions(
    x: float,
    y: float,
    composition: Composition,
    elements: list[str],
) -> list[tuple[float, float, str, str]]:
    """
    Candidate label anchor positions in data coordinates. We try both left and
    right placements, plus a few up/down diagonals. The outward direction is
    tried first, but final selection is determined by collision scoring.
    """
    cx, cy = 0.5, math.sqrt(3.0) / 6.0
    vx, vy = x - cx, y - cy
    norm = math.hypot(vx, vy) or 1.0
    ox, oy = 0.050 * vx / norm, 0.040 * vy / norm

    base: list[tuple[float, float, str, str]] = []
    if abs(ox) > 1e-8 or abs(oy) > 1e-8:
        base.append((x + ox, y + oy, "left" if ox >= 0 else "right", "bottom" if oy >= 0 else "top"))

    # Explicit left/right choices are important for clustered interior labels.
    choices = [
        (x + 0.045, y + 0.015, "left", "bottom"),
        (x - 0.045, y + 0.015, "right", "bottom"),
        (x + 0.045, y - 0.015, "left", "top"),
        (x - 0.045, y - 0.015, "right", "top"),
        (x + 0.060, y, "left", "center"),
        (x - 0.060, y, "right", "center"),
        (x, y + 0.045, "center", "bottom"),
        (x, y - 0.045, "center", "top"),
        (x + 0.080, y + 0.025, "left", "bottom"),
        (x - 0.080, y + 0.025, "right", "bottom"),
        (x + 0.080, y - 0.025, "left", "top"),
        (x - 0.080, y - 0.025, "right", "top"),
    ]

    out: list[tuple[float, float, str, str]] = []
    seen: set[tuple[float, float, str, str]] = set()
    for item in base + choices:
        rounded = (round(item[0], 4), round(item[1], 4), item[2], item[3])
        if rounded not in seen:
            out.append(item)
            seen.add(rounded)
    return out


def _choose_label_position(
    *,
    x: float,
    y: float,
    label: str,
    composition: Composition,
    elements: list[str],
    fontsize: int,
    placed_boxes: list[tuple[float, float, float, float]],
    marker_positions: list[tuple[float, float]],
    protected_boxes: list[tuple[float, float, float, float]],
) -> tuple[float, float, str, str, tuple[float, float, float, float]]:
    """
    Choose a label position by minimizing approximate overlap with previously
    placed labels, markers, and protected boxes such as the generated-candidate
    label. This keeps all labels but allows them to move left/right as needed.
    """
    xlim = (-0.08, 1.08)
    ylim = (-0.08, math.sqrt(3.0) / 2.0 + 0.10)

    best = None
    for lx, ly, ha, va in _candidate_label_positions(x, y, composition, elements):
        bbox = _label_bbox(lx, ly, label, fontsize=fontsize, ha=ha, va=va)

        overlap = sum(_bbox_overlap_area(bbox, other) for other in placed_boxes)
        overlap += 1.8 * sum(_bbox_overlap_area(bbox, other) for other in protected_boxes)

        # Keep labels from sitting on markers.
        marker_penalty = 0.0
        for mx, my in marker_positions:
            dist = math.hypot(lx - mx, ly - my)
            if dist < 0.045:
                marker_penalty += (0.045 - dist) ** 2

        # Soft boundary penalty.
        bx0, bx1, by0, by1 = bbox
        outside = 0.0
        outside += max(0.0, xlim[0] - bx0) + max(0.0, bx1 - xlim[1])
        outside += max(0.0, ylim[0] - by0) + max(0.0, by1 - ylim[1])

        # Prefer shorter leader lines if overlap is comparable.
        leader = math.hypot(lx - x, ly - y)

        score = 250.0 * overlap + 80.0 * marker_penalty + 8.0 * outside + 0.25 * leader
        if best is None or score < best[0]:
            best = (score, lx, ly, ha, va, bbox)

    assert best is not None
    _, lx, ly, ha, va, bbox = best
    return lx, ly, ha, va, bbox


def _vertex_protected_boxes() -> list[tuple[float, float, float, float]]:
    """
    Approximate reserved regions around the large ternary vertex labels.
    This prevents support-phase labels such as Cl$_2$ from being placed on top of
    the element labels (e.g. Cl at the top vertex).
    """
    h = math.sqrt(3.0) / 2.0
    return [
        (-0.09, 0.02, -0.10, -0.005),   # left vertex label
        (0.98, 1.10, -0.10, -0.005),    # right vertex label
        (0.44, 0.56, h + 0.02, h + 0.10),  # top vertex label
    ]


def infer_abx3_elements_order(elements: list[str], candidate_df: pd.DataFrame) -> list[str]:
    """
    For ABX3 halide perovskites, place A left, B right, X top.
    Falls back to the existing phase-diagram element order if the role cannot
    be inferred.
    """
    elements = [str(e) for e in elements]
    alkali = ["Li", "Na", "K", "Rb", "Cs"]
    group14 = ["Si", "Ge", "Sn", "Pb"]
    halogens = ["F", "Cl", "Br", "I"]

    a = next((el for el in alkali if el in elements), None)
    b = next((el for el in group14 if el in elements), None)
    x = next((el for el in halogens if el in elements), None)

    if a and b and x:
        return [a, b, x]

    # Fallback based on the first candidate formula if available.
    if not candidate_df.empty and "chemical_formula" in candidate_df.columns:
        try:
            comp = Composition(str(candidate_df["chemical_formula"].iloc[0]))
            el_amt = {str(el): amt for el, amt in comp.get_el_amt_dict().items()}
            # X is normally the element with the largest amount in ABX3.
            x_guess = max(el_amt.items(), key=lambda kv: kv[1])[0]
            remaining = [el for el in elements if el != x_guess]
            if len(remaining) == 2:
                return [remaining[0], remaining[1], x_guess]
        except Exception:
            pass

    return elements


def _draw_ternary_frame(ax, elements: list[str]) -> None:
    h = math.sqrt(3.0) / 2.0
    ax.plot([0.0, 1.0, 0.5, 0.0], [0.0, 0.0, h, 0.0], color="black", lw=1.5)

    ax.text(-0.035, -0.035, elements[0], ha="right", va="top", fontsize=15, fontweight="bold")
    ax.text(1.035, -0.035, elements[1], ha="left", va="top", fontsize=15, fontweight="bold")
    ax.text(0.5, h + 0.045, elements[2], ha="center", va="bottom", fontsize=15, fontweight="bold")

    ax.set_aspect("equal")
    ax.set_xlim(-0.08, 1.08)
    ax.set_ylim(-0.08, h + 0.10)
    ax.axis("off")


def _hull_edges_from_phase_diagram(pd_obj: PhaseDiagram) -> set[tuple[ComputedEntry, ComputedEntry]]:
    """Extract support-hull tie-line edges from a pymatgen PhaseDiagram."""
    edges: set[tuple[ComputedEntry, ComputedEntry]] = set()
    qhull_entries = list(getattr(pd_obj, "qhull_entries", []))
    facets = getattr(pd_obj, "facets", [])

    if qhull_entries and facets is not None:
        for facet in facets:
            try:
                entries = [qhull_entries[int(i)] for i in facet]
            except Exception:
                continue
            for a, b in itertools.combinations(entries, 2):
                key = tuple(sorted((a, b), key=lambda e: (e.composition.reduced_formula, e.energy)))
                edges.add(key)  # type: ignore[arg-type]

    if not edges:
        stable_entries = list(pd_obj.stable_entries)
        for a, b in itertools.combinations(stable_entries, 2):
            key = tuple(sorted((a, b), key=lambda e: (e.composition.reduced_formula, e.energy)))
            edges.add(key)  # type: ignore[arg-type]

    return edges


def _select_best_candidates(candidate_df: pd.DataFrame, n: int = 1) -> pd.DataFrame:
    """Label the lowest-energy-above-hull candidate, or passed candidate if available."""
    if candidate_df.empty:
        return candidate_df

    df = candidate_df.copy()
    if "e_above_hull_eV_per_atom" in df.columns:
        df = df.sort_values("e_above_hull_eV_per_atom", ascending=True)

    if "passed" in df.columns and df["passed"].fillna(False).any():
        df = df[df["passed"].fillna(False)]

    return df.head(n)


def plot_candidate_stability_bar(artifact: PhaseDiagramArtifact, output_path: str | Path) -> Path:
    df = artifact.candidate_df.copy()
    if df.empty:
        raise ValueError(f"No candidate records found in {artifact.artifact_dir}")

    df = df.sort_values("e_above_hull_eV_per_atom", ascending=True)
    labels = [
        f"{Composition(str(formula)).reduced_formula}\n{i}"
        for i, formula in enumerate(df["chemical_formula"].astype(str), start=1)
    ]

    fig, ax = plt.subplots(figsize=(max(7, 0.45 * len(df)), 4.5))
    colors = df["passed"].map({True: "tab:green", False: "tab:red"}).fillna("tab:gray")
    ax.bar(labels, df["e_above_hull_eV_per_atom"].astype(float), color=colors, alpha=0.85)

    if "cutoff_eV_per_atom" in df.columns and not df["cutoff_eV_per_atom"].isna().all():
        ax.axhline(float(df["cutoff_eV_per_atom"].iloc[0]), linestyle="--", linewidth=1)

    ax.set_ylabel("Energy above hull (eV/atom)")
    ax.set_xlabel("Generated candidate")
    ax.set_title(f"Candidate stability: {artifact.metadata.get('chemical_system', artifact.artifact_dir.name)}")
    ax.tick_params(axis="x", rotation=90)
    fig.tight_layout()

    output_path = Path(output_path).expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=350, bbox_inches="tight")
    fig.savefig(output_path.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)
    return output_path



def _maybe_adjust_labels(ax, texts: list, *, enabled: bool = True) -> None:
    """
    Reduce label overlaps. If adjustText is installed, use force-based label
    placement. Otherwise, keep deterministic offsets from the annotate calls.

    Install optional dependency for best results:
        pip install adjustText
    """
    if not enabled or not texts:
        return

    if adjust_text is None:
        return

    adjust_text(
        texts,
        ax=ax,
        expand=(1.15, 1.25),
        force_text=(0.25, 0.35),
        force_static=(0.15, 0.25),
        force_pull=(0.02, 0.04),
        max_move=(18, 18),
        min_arrow_len=8,
        arrowprops=dict(arrowstyle="-", color="0.45", lw=0.5, alpha=0.75),
    )


def plot_ternary_pd_with_candidates(
    artifact: PhaseDiagramArtifact,
    output_path: str | Path,
    *,
    elements_order: Optional[list[str]] = None,
    label_all_stable: bool = True,
    adjust_labels: bool = True,
    stable_label_fontsize: int = 10,
    candidate_label_fontsize: int = 10,
    legend_fontsize: int = 11,
    stable_label_mode: str = "boundary",
    stable_label_placement: str = "collision",
    boundary_label_threshold: float = 0.035,
    stable_label_min_candidate_distance: float = 0.035,
) -> Path:
    pd_obj = artifact.phase_diagram
    elements = [str(el) for el in pd_obj.elements]
    if len(elements) != 3:
        raise ValueError(f"Ternary plot requires 3 elements. Got {elements}.")

    if elements_order is None:
        elements = infer_abx3_elements_order(elements, artifact.candidate_df)
    else:
        if set(elements_order) != set(elements):
            raise ValueError(f"elements_order={elements_order} does not match elements={elements}")
        elements = elements_order

    fig, ax = plt.subplots(figsize=(7.2, 6.2))
    _draw_ternary_frame(ax, elements)

    # Draw support-only hull tie-lines.
    for entry_a, entry_b in _hull_edges_from_phase_diagram(pd_obj):
        xa, ya = _ternary_xy(entry_a.composition, elements)
        xb, yb = _ternary_xy(entry_b.composition, elements)
        ax.plot([xa, xb], [ya, yb], color="black", lw=1.2, zorder=1)

    # Stable support entries.
    stable_entries = sorted(
        pd_obj.stable_entries,
        key=lambda e: (e.composition.num_atoms, e.composition.reduced_formula),
    )
    stable_xy = [_ternary_xy(entry.composition, elements) for entry in stable_entries]
    ax.scatter(
        [xy[0] for xy in stable_xy],
        [xy[1] for xy in stable_xy],
        s=36,
        marker="o",
        facecolors="white",
        edgecolors="black",
        linewidths=0.9,
        zorder=3,
        label="Stable support entries",
    )

    # Precompute candidate positions so stable labels close to the generated point
    # can be suppressed. This avoids the most common overlap in crowded regions.
    candidates = make_candidate_entries(artifact.candidate_df)
    candidate_positions = [_ternary_xy(entry.composition, elements) for entry in candidates]

    texts = []
    placed_boxes: list[tuple[float, float, float, float]] = []
    marker_positions: list[tuple[float, float]] = list(stable_xy) + candidate_positions

    # Reserve space around the generated candidate label so stable labels do not
    # get placed on top of it.
    protected_boxes: list[tuple[float, float, float, float]] = _vertex_protected_boxes()
    if candidates:
        for _, row in _select_best_candidates(artifact.candidate_df.copy(), n=1).iterrows():
            c = Composition(str(row["chemical_formula"]))
            cx, cy = _ternary_xy(c, elements)
            # Approximate the candidate label box at the default annotation position.
            protected_boxes.append(
                _label_bbox(
                    cx + 0.060,
                    cy - 0.045,
                    f"{c.reduced_formula} Ehull",
                    fontsize=candidate_label_fontsize,
                    ha="left",
                    va="top",
                )
            )

    candidate_label_formulas: set[str] = set()
    if candidates:
        for _, row in _select_best_candidates(artifact.candidate_df.copy(), n=1).iterrows():
            candidate_label_formulas.add(Composition(str(row["chemical_formula"])).reduced_formula)

    if label_all_stable and stable_label_mode != "none":
        seen: set[str] = set()
        for entry in stable_entries:
            raw_label = entry.composition.reduced_formula
            if raw_label in seen:
                continue
            seen.add(raw_label)

            # Skip pure-element support entries; the vertex labels already show them.
            if len(entry.composition.elements) == 1:
                continue

            # Do not duplicate the label of the selected generated candidate.
            if raw_label in candidate_label_formulas:
                continue

            is_boundary = _is_boundary_composition(
                entry.composition,
                elements,
                threshold=boundary_label_threshold,
            )

            if stable_label_mode == "boundary" and not is_boundary:
                continue

            x, y = _ternary_xy(entry.composition, elements)

            if stable_label_mode == "boundary":
                too_close_to_candidate = any(
                    math.hypot(x - cx, y - cy) < stable_label_min_candidate_distance
                    for cx, cy in candidate_positions
                )
                if too_close_to_candidate and len(entry.composition.elements) > 1:
                    continue

            pretty_label = _pretty_formula(raw_label)
            if stable_label_placement == "collision":
                lx, ly, ha, va, bbox = _choose_label_position(
                    x=x,
                    y=y,
                    label=raw_label,
                    composition=entry.composition,
                    elements=elements,
                    fontsize=stable_label_fontsize,
                    placed_boxes=placed_boxes,
                    marker_positions=marker_positions,
                    protected_boxes=protected_boxes,
                )
                txt = ax.annotate(
                    pretty_label,
                    (x, y),
                    xytext=(lx, ly),
                    textcoords="data",
                    fontsize=stable_label_fontsize,
                    color="black",
                    ha=ha,
                    va=va,
                    zorder=4,
                )
                placed_boxes.append(bbox)
            else:
                dx, dy, ha, va = _stable_label_offset(entry.composition, elements)
                txt = ax.annotate(
                    pretty_label,
                    (x, y),
                    fontsize=stable_label_fontsize,
                    color="black",
                    xytext=(dx, dy),
                    textcoords="offset points",
                    ha=ha,
                    va=va,
                    zorder=4,
                )
            texts.append(txt)

    # Generated candidates as overlay only.
    if candidates:
        candidate_rows = artifact.candidate_df.copy()
        candidate_xy = [_ternary_xy(entry.composition, elements) for entry in candidates]
        candidate_colors = (
            candidate_rows.get("passed", pd.Series([False] * len(candidate_rows)))
            .map({True: "tab:green", False: "tab:red"})
            .fillna("tab:red")
            .to_list()
        )

        ax.scatter(
            [xy[0] for xy in candidate_xy],
            [xy[1] for xy in candidate_xy],
            s=75,
            marker="s",
            c=candidate_colors[: len(candidate_xy)],
            edgecolors="black",
            linewidths=0.7,
            zorder=5,
            label="Generated candidates",
        )

        for _, row in _select_best_candidates(candidate_rows, n=1).iterrows():
            comp = Composition(str(row["chemical_formula"]))
            x, y = _ternary_xy(comp, elements)
            ehull = _safe_float(row.get("e_above_hull_eV_per_atom"))
            label = _pretty_formula(str(row["chemical_formula"]))
            if not math.isnan(ehull):
                label += "\n" + rf"$E_{{hull}}={ehull:.3f}$ eV/atom"

            txt = ax.annotate(
                label,
                (x, y),
                fontsize=9,
                color="tab:blue",
                fontweight="bold",
                xytext=(16, -24),
                textcoords="offset points",
                zorder=6,
                bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="none", alpha=0.82),
            )
            texts.append(txt)

    if stable_label_placement != "collision":
        _maybe_adjust_labels(ax, texts, enabled=adjust_labels)

    ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.08), ncol=2, frameon=False, fontsize=legend_fontsize)

    output_path = Path(output_path).expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=350, bbox_inches="tight")
    fig.savefig(output_path.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_all_from_run(
    run_root: str | Path,
    output_dir: str | Path,
    *,
    elements_order: Optional[list[str]] = None,
    label_all_stable: bool = True,
    adjust_labels: bool = True,
    stable_label_fontsize: int = 10,
    candidate_label_fontsize: int = 10,
    legend_fontsize: int = 11,
    stable_label_mode: str = "boundary",
    stable_label_placement: str = "collision",
    boundary_label_threshold: float = 0.035,
) -> list[Path]:
    output_dir = Path(output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    artifact_dirs = discover_phase_diagram_dirs(run_root)
    if not artifact_dirs:
        raise RuntimeError(f"No phase_diagram_metadata.json files found below {run_root}")

    written: list[Path] = []
    for artifact_dir in artifact_dirs:
        artifact = load_phase_diagram_artifact(artifact_dir)

        # Include parent call directory name to avoid output filename collisions.
        call_name = artifact_dir.parents[1].name if len(artifact_dir.parents) > 1 else artifact_dir.parent.name
        stem = f"{call_name}_{artifact_dir.name}"

        try:
            written.append(plot_candidate_stability_bar(artifact, output_dir / f"{stem}_candidate_ehull_bar.png"))
        except Exception as exc:
            print(f"[WARN] Could not write bar plot for {artifact_dir}: {exc}")

        n_elements = len(artifact.phase_diagram.elements)
        if n_elements == 3:
            try:
                written.append(
                    plot_ternary_pd_with_candidates(
                        artifact,
                        output_dir / f"{stem}_ternary_pd_overlay_clean.png",
                        elements_order=elements_order,
                        label_all_stable=label_all_stable,
                        adjust_labels=adjust_labels,
                        stable_label_fontsize=stable_label_fontsize,
                        candidate_label_fontsize=candidate_label_fontsize,
                        legend_fontsize=legend_fontsize,
                        stable_label_mode=stable_label_mode,
                        stable_label_placement=stable_label_placement,
                        boundary_label_threshold=boundary_label_threshold,
                    )
                )
            except Exception as exc:
                print(f"[WARN] Could not write ternary plot for {artifact_dir}: {exc}")
        else:
            print(f"[INFO] Skipping non-ternary phase diagram ({n_elements} elements): {artifact_dir}")

    return written


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "run_root",
        help="Parent directory, tool-call directory, or phase-diagram artifact directory.",
    )
    parser.add_argument(
        "--output-dir",
        default="phase_diagram_plots_clean",
        help="Directory where plots should be written.",
    )
    parser.add_argument(
        "--elements-order",
        nargs=3,
        default=None,
        metavar=("LEFT", "RIGHT", "TOP"),
        help=(
            "Optional ternary vertex order for a single chemical system. "
            "Do not use this when plotting multiple different systems unless all "
            "systems have the same three elements. For ABX3 halides, the script "
            "auto-infers A left, B right, X top."
        ),
    )
    parser.add_argument(
        "--no-stable-labels",
        action="store_true",
        help="Hide labels for stable support entries and label only the generated candidate.",
    )
    parser.add_argument(
        "--no-adjust-labels",
        action="store_true",
        help="Disable optional label-overlap adjustment.",
    )
    parser.add_argument(
        "--stable-label-fontsize",
        type=int,
        default=11,
        help="Font size for stable support-entry labels. Default: 11.",
    )
    parser.add_argument(
        "--candidate-label-fontsize",
        type=int,
        default=11,
        help="Font size for generated-candidate labels. Default: 11.",
    )
    parser.add_argument(
        "--legend-fontsize",
        type=int,
        default=12,
        help="Font size for legend labels such as 'Stable support entries' and 'Generated candidates'. Default: 12.",
    )
    parser.add_argument(
        "--stable-label-mode",
        choices=("boundary", "all", "none"),
        default="boundary",
        help=(
            "Which stable support-entry labels to show. "
            "'boundary' labels only elemental/binary edge phases and avoids crowded "
            "interior ternary labels. Default: boundary."
        ),
    )
    parser.add_argument(
        "--boundary-label-threshold",
        type=float,
        default=0.035,
        help=(
            "Ternary fraction threshold used to decide whether a support phase is "
            "on a boundary edge. Default: 0.035."
        ),
    )
    parser.add_argument(
        "--stable-label-placement",
        choices=("collision", "outward"),
        default="collision",
        help=(
            "How to place stable support-entry labels. 'collision' chooses left/"
            "right/up/down data-coordinate label positions by minimizing overlap "
            "with existing labels, markers, vertex labels, and the candidate-label "
            "area, without drawing guiding lines, and keeps labels closer to their points. 'outward' uses simple "
            "deterministic offsets. Default: collision."
        ),
    )
    args = parser.parse_args()

    written = plot_all_from_run(
        args.run_root,
        args.output_dir,
        elements_order=args.elements_order,
        label_all_stable=not args.no_stable_labels,
        adjust_labels=not args.no_adjust_labels,
        stable_label_fontsize=args.stable_label_fontsize,
        candidate_label_fontsize=args.candidate_label_fontsize,
        legend_fontsize=args.legend_fontsize,
        stable_label_mode=args.stable_label_mode,
        stable_label_placement=args.stable_label_placement,
        boundary_label_threshold=args.boundary_label_threshold,
    )

    for path in written:
        print(path)


if __name__ == "__main__":
    main()

