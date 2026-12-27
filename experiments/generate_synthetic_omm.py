"""Generate a deterministic synthetic OMM catalogue from a reference catalogue."""

import argparse
import copy
import json
import random
from pathlib import Path

def generate_catalog(base_data, target_size):
    synthetic = []
    base_size = len(base_data)

    if target_size <= base_size:
        subset = random.sample(base_data, target_size)
        for i, sat in enumerate(subset):
            new_sat = copy.deepcopy(sat)
            new_sat['NORAD_CAT_ID'] = sat.get('NORAD_CAT_ID', i)
            new_sat['OBJECT_ID'] = sat.get('OBJECT_ID', f"ORIG-{i}")
            synthetic.append(new_sat)
        return synthetic

    for i, sat in enumerate(base_data):
        new_sat = copy.deepcopy(sat)
        new_sat['NORAD_CAT_ID'] = sat.get('NORAD_CAT_ID', i)
        new_sat['OBJECT_ID'] = sat.get('OBJECT_ID', f"ORIG-{i}")
        synthetic.append(new_sat)

    current_id = 100000
    while len(synthetic) < target_size:
        source_sat = base_data[random.randint(0, base_size - 1)]
        new_sat = copy.deepcopy(source_sat)

        new_sat['MEAN_ANOMALY'] = (new_sat['MEAN_ANOMALY'] + random.uniform(0, 360.0)) % 360.0
        new_sat['RA_OF_ASC_NODE'] = (new_sat['RA_OF_ASC_NODE'] + random.uniform(0, 360.0)) % 360.0
        new_sat['ARG_OF_PERICENTER'] = (new_sat['ARG_OF_PERICENTER'] + random.uniform(-5.0, 5.0)) % 360.0
        new_sat['NORAD_CAT_ID'] = current_id
        new_sat['OBJECT_ID'] = f"SYNT-{current_id}"
        new_sat['OBJECT_NAME'] = f"SYNTHETIC {current_id}"

        synthetic.append(new_sat)
        current_id += 1

    return synthetic

def main():
    parser = argparse.ArgumentParser(description="Generate synthetic OMM catalogues.")
    parser.add_argument("--input", required=True, type=Path, help="Path to reference active_omm.json")
    parser.add_argument("--output", required=True, type=Path, help="Path for generated catalogue")
    parser.add_argument("--size", required=True, type=int, help="Target catalogue size")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for deterministic output")
    args = parser.parse_args()

    random.seed(args.seed)

    with open(args.input, "r", encoding="utf-8") as f:
        base_data = json.load(f)

    synthetic = generate_catalog(base_data, args.size)

    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(synthetic, f, indent=2)
    print(f"{args.output}: {len(synthetic)} records")

if __name__ == "__main__":
    main()
