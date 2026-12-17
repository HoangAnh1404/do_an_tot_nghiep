# Validation threshold and false-positive analysis plan — 2026-11-23

Implement the user's approved direction: inspect FP/FN, select a probability
threshold on val, and prepare a separate CE [1,2] ablation. Existing training
runs, defaults, original data and checkpoints stay intact.

Use the existing Python/PyTorch/PIL pipeline. Extend tiled inference to return
FP32 change probabilities, then apply the documented rule p(change) > threshold.
Default 0.5 preserves the binary argmax tie convention. Reuse normalization,
padding exclusion, global confusion counts and qualitative figures.

- [x] Tests first: threshold equality, padding, streaming threshold counts versus
  direct calculation, global F1 selection, val-only restriction, stale/subset
  artifacts, downstream inference and isolated ablation config.
- [x] Implement probability inference and bounded AMP-to-FP32 recovery.
- [x] Implement val-only threshold sweep using threshold-bin histograms. Save
  CSV/JSON/curve and baseline-versus-selected FP/FN figures for worst FP pairs.
- [x] Expose tune-threshold, evaluate/predict/demo threshold controls. Full-val
  artifacts bind the threshold to checkpoint SHA256 and preprocessing; subset
  artifacts are provisional and cannot be applied as a finalized decision.
- [x] Add CE [1,2] config with a new run directory; all other training choices
  match improved config. This is a fresh LEVIR-initialized experiment, not resume.
- [x] Run unit tests and a bounded real-checkpoint smoke; prepare PowerShell
  commands for full val calibration and training without starting those jobs.

Tie breaking: highest global class-1 F1, then closest to 0.5, then smaller
threshold. No test-set tuning, per-image threshold, pixel sampling, masks on SSD,
or promised F1 improvement. Full tuning streams all valid original pixels and
reports the original-pair scope. Inspect up to eval.save_limit worst-FP pairs;
re-infer only those pairs to export figures after the global threshold is known.

Delivery: 88 tests passed including CUDA; strict373/373 real V6 load and3val-pair
preview completed. Reviewer found no critical/important defects; pair-count
integrity hardening added and tested. No full val/test or long CE2 training run.
