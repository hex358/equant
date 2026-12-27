"""Compare baseline conjunction output with stable-NORAD truth."""
import argparse
import struct
import sys


def load_truth_pairs(path):
    with open(path, "rb") as handle:
        header = handle.read(72)
        if len(header) != 72:
            raise ValueError("truth header is truncated")
        magic, version, record_type, signature, object_count, pair_count, horizon, step, radius, reserved, epoch = \
            struct.unpack("<8sIIQQQddffd", header)
        if magic != b"EQTRUTH1" or version != 1 or record_type != 1:
            raise ValueError("unsupported truth format")
        records = handle.read(pair_count * 8)
        if len(records) != pair_count * 8:
            raise ValueError("truth records are truncated")
        return {tuple(sorted(pair)) for pair in struct.iter_unpack("<II", records)}


def load_csv_index_to_norad(path):
    mapping = {}
    with open(path, "r") as handle:
        handle.readline()
        for line in handle:
            fields = line.strip().split(",")
            if len(fields) < 10:
                continue
            mapping[int(fields[0])] = int(fields[9])
    return mapping


def load_baseline_pairs(path, index_to_norad):
    pairs, unmapped = set(), 0
    with open(path, "r") as handle:
        handle.readline()
        for line in handle:
            fields = line.strip().split(";")
            if len(fields) < 11:
                continue
            first, second = int(fields[0]), int(fields[9])
            if first not in index_to_norad or second not in index_to_norad:
                unmapped += 1
                continue
            a, b = index_to_norad[first], index_to_norad[second]
            if a != b:
                pairs.add(tuple(sorted((a, b))))
    return pairs, unmapped


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("truth")
    parser.add_argument("baseline_input")
    parser.add_argument("baseline_output")
    arguments = parser.parse_args()
    truth_pairs = load_truth_pairs(arguments.truth)
    index_to_norad = load_csv_index_to_norad(arguments.baseline_input)
    baseline_pairs, unmapped = load_baseline_pairs(arguments.baseline_output, index_to_norad)
    found = truth_pairs & baseline_pairs
    missed = truth_pairs - baseline_pairs
    recall = 100.0 * len(found) / len(truth_pairs) if truth_pairs else 0.0
    print("truth_pairs,baseline_pairs,unmapped,found,missed,recall_percent")
    print("%d,%d,%d,%d,%d,%.2f" % (len(truth_pairs), len(baseline_pairs), unmapped,
                                     len(found), len(missed), recall))
    return 0


if __name__ == "__main__":
    sys.exit(main())
