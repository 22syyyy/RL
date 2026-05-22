Analysis and plotting scripts for rollout inspection.

Files:
- `plot_eval_trace_compare.py`: trace comparison and single-trace plots
- `plot_high_level_velocity_single.py`: high-level `vx/vy/vz` command vs actual
- `plot_low_level_tracking_single.py`: legacy low-level tracking plot
- `plot_px4_low_level_single.py`: local PX4-like controller internals (`acc_cmd`, `rate_sp`, `thrust`, `torque`)

Typical usage:
- run eval with `--dump_csv`
- feed the exported CSV into one of the plotting scripts in this directory
