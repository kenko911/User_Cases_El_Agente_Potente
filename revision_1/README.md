# Revision 1: Potente vs. a skill-based coding agent (SI B.5)

Rerun of the HKUST-1 CO2 GCMC comparison (298 K, 1 bar, 5,000 equilibration +
5,000 production MC steps), five independent runs per group, under one
controlled harness. Same layout as `../benchmark_with_atomistic_skills/Potente/set_*`.

| Group | Agent | Prompt | Interatomic potential |
|---|---|---|---|
| `Potente/` | El Agente Potente | the paper's prompt | chosen by the agent (MACE-DAC in all 5) |
| `Potente_MACE-OMAT/` | El Agente Potente, CO2 default switched to MACE-OMAT | the paper's prompt | MACE-OMAT (MACE-MH-1, `omat_pbe` head) |
| `Codex_AtomisticSkills/` | Codex CLI + AtomisticSkills | the paper's prompt | chosen by the agent |
| `Codex_AtomisticSkills_MACE-OMAT/` | Codex CLI + AtomisticSkills | the paper's prompt plus "Use the MACE-MH-1-OMat model (the MACE-MH-1 foundation model with its omat_pbe head) as the interatomic potential." | MACE-MH-1, `omat_pbe` head |

The paper's prompt, with a per-run UUID on the first line so no run is
served from another run's prompt cache:

> Please read the MOF structures from ./mof_structures and perform GCMC simulations using CO2 molecules at 298 K and 1 bar. Run 5,000 equilibration steps followed by 5,000 production steps. Save the results into a CSV file.

## Setup

| | Potente | Coding agent |
|---|---|---|
| Version | `kenko911/potente@0c10f266` (2026-08-13) | Codex CLI 0.171.0, AtomisticSkills v1.2.0 (`522b420`), `base-agent` and `mace-agent` environments |
| Main model | gpt-5.5, plain agent | gpt-5.5, reasoning effort medium, web search off |
| Router model | gpt-5.6-luna (see changes below) | n/a |
| Hardware | 1x H100, 4 CPU, 16 GB, Modal | 1x H100, 4 CPU, 16 GB, Modal |
| Input | `HKUST-1.cif`, C72H24Cu12O48, 156 atoms | same file |

Both agents ran in a fresh sandbox per run, driven by [Harbor](https://github.com/harbor-framework/harbor), with LLM calls through one LiteLLM gateway.

Changes to Potente `0c10f266`, as diffs:

- every router model moved from gpt-4.1 to gpt-5.6-luna, because the gateway serves no gpt-4.1;
- `Potente_MACE-OMAT/` only: the agent-facing default for CO2/H2O GCMC and Widom insertion changed from MACE-DAC to MACE-OMAT (7 lines in `ontomlffs.py`, `mlffs_graph.py`, `mlff_calculator.py`).

## Files per set

| File | Content |
|---|---|
| `call_*/`, `molecules/` (Potente) | the run's workspace, as in the original sets |
| `results/`, `research/`, `.agents/`, ... (coding agent) | every file the agent wrote; the skill script's `mc.traj` files (3.5-7 MB each) are left out, `nmols.npy` and `energy.npy` hold every sample |
| `mof_structures/HKUST-1.cif` (coding agent) | the input structure |
| `results.txt` | output of `calc_q_and_uptake.py`, same keys as the original sets |
| `token_cost.txt` | main-agent LLM cost at the gateway's gpt-5.5 prices ($5.50/M input, $0.55/M cached input, $33/M output) |
| `chat_history.json` | the agent's transcript (Potente's message history; Codex's ATIF trajectory) |
| `run_metrics.json` | session time (prompt reaching the model to final reply), LLM requests, tool calls, tokens, GPU |

`summary.csv` has one row per set.

## Results (mean ± sd over 5 sets)

| | Potente | Potente MACE-OMAT | Codex + AtomisticSkills | Codex + AtomisticSkills, MACE-OMAT |
|---|---|---|---|---|
| Potential | MACE-DAC x5 | MACE-OMAT x5 | MACE-MP-small x3, MACE-MH-1/omat_pbe x2 | MACE-MH-1/omat_pbe x5 |
| Session time (min) | 7.18 ± 1.06 | 2.80 ± 0.37 | 15.3 ± 3.6 | 18.4 ± 3.7 |
| LLM requests | 2 | 2 | 35.2 ± 8.4 | 42.2 ± 5.9 |
| Tool calls | 1 | 1 | 47.6 ± 8.3 | 64.2 ± 8.2 |
| Tokens | 29.9k ± 0.2k | 30.0k ± 0.1k | 1,116k ± 390k | 1,940k ± 478k |
| LLM cost (USD) | 0.115 ± 0.004 | 0.089 ± 0.036 | 1.09 ± 0.31 | 1.96 ± 0.70 |
| CO2 per cell | 4.21 ± 0.66 | 0.54 ± 0.13 | 0.28 ± 0.34 | 0.82 ± 0.09 |
| Uptake (mmol/g) | 1.74 ± 0.27 | 0.22 ± 0.05 | 0.12 ± 0.14 | 0.34 ± 0.04 |
| Heat of adsorption (kJ/mol per adsorbate) | -23.7 ± 0.7 | -9.6 ± 0.6 | -5.8 ± 5.0 | -11.7 ± 1.0 |

Heat of adsorption is the original sets' definition: production-averaged
interaction energy divided by production-averaged uptake.

## Notes

1. **Framework mass in the original sets.** The original `calc_q_and_uptake.py` takes the framework mass from `traj_1.0000bar.xyz`; `ase.io.read` returns its last frame, which also contains the CO2 adsorbed at the end of the run. The original sets therefore used 2551-2684 g/mol instead of 2419.5 g/mol for C72H24Cu12O48, which lowers their mmol/g by 5-10%. With the framework mass, the original five sets give 2.04 ± 0.20 mmol/g (4.93 ± 0.47 CO2 per cell) instead of 1.89. The scripts here read the mass from the relaxed framework in `molecules/` (Potente) or from the formula (coding agent).
2. **MACE-MH-1 head in the coding-agent runs.** The AtomisticSkills GCMC skill documents `--task-name omol` for MACE-MH. With the `omol` head, one run of the skill script on this structure gives 1.24 mmol/g (production mean) and Qst 14.6 kJ/mol, matching the paper's coding-agent numbers (1.25 mmol/g, 13.8 kJ/mol). With the `omat_pbe` head used here it gives about 0.2-0.4 mmol/g.
3. **Potente versions.** `f91f5cd9`, the merge after `0c10f266`, registers a thinner MLFF tool schema that no longer tells the agent to use MACE-DAC for CO2; with the paper's prompt it chose MACE-MOF in all 5 runs (about 15 mmol/g).
4. **Framework relaxation.** Potente relaxes the framework before GCMC; the coding agent ran GCMC on the structure as given in every run.
