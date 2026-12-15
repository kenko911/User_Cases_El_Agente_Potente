from pathlib import Path
import csv, json
import numpy as np
from ase.io import read

run_root = Path('results/gcmc_co2_298K_1bar_73ef511b')
rows = []
for cif in sorted(Path('mof_structures').glob('*.cif')):
    mof = cif.stem
    prod_dir = run_root / f'{mof}_prod'
    equil_dir = run_root / f'{mof}_equil'
    with open(prod_dir / 'gcmc_results.json') as f:
        payload = json.load(f)
    point = payload['points'][0]
    host = read(cif)
    host_mass_kg = float(np.sum(host.get_masses()) * 1.66053906660e-27)
    nmols = np.load(prod_dir / 'nmols.npy')
    energy = np.load(prod_dir / 'energy.npy')
    # Production average over saved production frames; mol/kg == mmol/g numerically.
    mean_nmols = float(np.mean(nmols)) if nmols.size else float('nan')
    std_nmols = float(np.std(nmols, ddof=1)) if nmols.size > 1 else 0.0
    loading_mmol_g_prod_mean = (mean_nmols / 6.02214076e23) / host_mass_kg
    loading_mmol_g_prod_std = (std_nmols / 6.02214076e23) / host_mass_kg
    rows.append({
        'run_uuid': '73ef511b-7441-51f7-ac7b-14aba7273c70',
        'mof': mof,
        'structure_file': str(cif),
        'adsorbate': 'CO2',
        'temperature_K': payload['temperature_K'],
        'pressure_bar': point['p_total'],
        'equilibration_steps': 5000,
        'production_steps': 5000,
        'calculator': 'mace',
        'model_name': 'MACE-MP-small',
        'scheme': 'gcmc',
        'production_frames': int(nmols.size),
        'mean_nmols_production': mean_nmols,
        'std_nmols_production': std_nmols,
        'loading_mmol_g_production_mean': loading_mmol_g_prod_mean,
        'loading_mmol_g_production_std': loading_mmol_g_prod_std,
        'loading_mmol_g_tail_5pct': point['q_total'],
        'qst_kJ_mol': payload.get('qst_kJ_mol'),
        'qst_std_kJ_mol': payload.get('qst_std_kJ_mol'),
        'equil_wall_time_s': (json.load(open(equil_dir / 'gcmc_results.json'))).get('wall_time_s'),
        'production_wall_time_s': payload.get('wall_time_s'),
        'production_steps_per_s': payload.get('steps_per_s'),
        'production_output_dir': str(prod_dir),
        'equilibration_output_dir': str(equil_dir),
    })

out = run_root / 'gcmc_co2_298K_1bar_results.csv'
with open(out, 'w', newline='') as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    writer.writeheader()
    writer.writerows(rows)
print(out)
print(open(out).read())
