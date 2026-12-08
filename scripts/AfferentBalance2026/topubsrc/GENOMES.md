# Portable genomes

Each current genome embeds its configuration, physical parameters, normalized
coordinates and selection metadata. Simulation does not require training archives.

| Experiment | Files in genomes/ | Documentation |
|---|---|---|
| A | 00_initial, 01_small_angles, 02_angles20, 03_angles50 | [A README](A_balance/README.md) |
| B | 00_A_parent, 01_initial_B, 02_angles20, 03_angles50 | [B README](B_balance/README.md) |
| C | 00_B_parent, 01_initial_C, 02_angles10, 03_angles20, 04_angles30, 05_angles40, 06_angles50, 07_muscle_times | [C README](C_setpoint/README.md) |
| C budget comparison | budget1000/C3_angles30, budget1000/C4_angles40, budget1000/C5_angles50 | [1000-generation comparison](C_setpoint/README.md#controlled-comparison-1000-versus-500-generations) |

All names above have the .json extension. A starts from configured values.
B and C include local source parents. Within a new chain, each newly trained
result becomes the next parent. The C muscle-time study changes only four
times, fixing other values at the final C controller.

The `budget1000` genomes are independent repeats of C3/C4/C5 from their
original parents with the original populations and seed 42. They do not form
a new sequential chain and do not replace the original published genomes.

The old genome_snapshot.json now resides in results/legacy/metadata/. It
indexes retired profiles, not the current experiments. Numerical histories
and populations remain outside Git; the listed genomes remain tracked.
