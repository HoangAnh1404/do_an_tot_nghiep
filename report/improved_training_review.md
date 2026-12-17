# Independent review — improved training

A fresh read-only reviewer inspected the approved plan and new loss,
validation aggregation, crop sampling, config migration, trainer/resume,
ablation configs, pretrained loader integration and plotting changes.
No material correctness issue was reported.

The review confirmed weighted CE uses the target-weight denominator, Dice
excludes padding and operates in FP32, foreground sampling handles sparse and
small images without dropping empty pairs, validation remains deterministic,
and resume restores RNG after initialization. Runtime checks were performed
by the main agent only, to avoid competing Torch/GPU processes.

Matters requiring separate evidence remain explicit: benchmark improvement
needs completed comparable runs, and the original download provenance of the
local pretrained binary remains unverified. No claim of improved F1 is made.
