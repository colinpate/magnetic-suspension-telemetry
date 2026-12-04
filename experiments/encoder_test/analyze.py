"""Reproduce the static Stumpjumper reference-linkage check."""

import csv
import math
from pathlib import Path

LINK_ARM_MM = 125.0
COUNTS_PER_REVOLUTION = 4096


def main():
    source = Path(__file__).with_name("encoder_test_1.csv")
    with source.open(newline="") as stream:
        readings = [(float(row["mm"]), int(row["counts"])) for row in csv.DictReader(stream)]

    # Use the maximum measured separation to set the encoder's angle offset.
    max_distance, anchor_count = max(readings, key=lambda reading: reading[0])
    anchor_angle = math.acos(max_distance / (2 * LINK_ARM_MM))
    errors = []
    for distance, count in readings:
        delta_counts = (count - anchor_count + COUNTS_PER_REVOLUTION // 2) % COUNTS_PER_REVOLUTION
        delta_counts -= COUNTS_PER_REVOLUTION // 2
        angle = anchor_angle + math.tau * delta_counts / COUNTS_PER_REVOLUTION
        predicted_distance = 2 * LINK_ARM_MM * math.cos(angle)
        errors.append(predicted_distance - distance)

    print(f"Static measurements: {len(readings)}")
    print(f"Measured distance range: {max_distance - min(d for d, _ in readings):g} mm")
    print(f"RMSE: {math.sqrt(math.fsum(e * e for e in errors) / len(errors)):.3f} mm")
    print(f"Maximum absolute error: {max(map(abs, errors)):.3f} mm")


if __name__ == "__main__":
    main()
