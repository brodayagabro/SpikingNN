# Regression inputs

These small, immutable JSON inputs exercise fitness compatibility, trajectory
hashes and changes to the success window. They are test data, not runnable
experimental profiles. Only fixtures consumed by the retained tests are included.
Current training configurations live in A_balance/configs, B_balance/configs
and C_setpoint/configs. Do not regenerate fitness_metrics_v1.json when changing
fitness: its first nine metrics and trajectory hashes protect physical dynamics.
