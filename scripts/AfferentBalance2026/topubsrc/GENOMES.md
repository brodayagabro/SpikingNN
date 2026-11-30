# Portable genomes

Each current genome embeds its configuration, physical parameters, normalized
coordinates and selection metadata. Simulation does not require training archives.

| Experiment | Files in genomes/ | Documentation |
|---|---|---|
| A | 00_initial, 01_small_angles, 02_angles20, 03_angles50 | [A README](A_balance/README.md) |
| B | 00_A_parent, 01_initial_B, 02_angles20, 03_angles50 | [B README](B_balance/README.md) |
| C | 00_B_parent, 01_initial_C, 02_angles10, 03_angles20, 04_angles30, 05_angles40, 06_angles50, 07_muscle_times | [C README](C_setpoint/README.md) |

All names above have the .json extension. A starts from configured values.
B and C include local source parents. Within a new chain, each newly trained
result becomes the next parent. The C muscle-time study changes only four
times, fixing other values at the final C controller.

The old genome_snapshot.json now resides in results/legacy/metadata/. It
indexes retired profiles, not the current experiments. Numerical histories
and populations remain outside Git; the listed genomes remain tracked.
