# Pretrained and class-imbalance training plan — 2026-11-17

Goal: implement the user's approved direction after the random-initialized
ChangeFormer run reached validation class-1 F1 0.421887. Preserve all existing
data, results and checkpoints. No long training or full test evaluation.

Architecture remains official ChangeFormerV6, two RGB inputs, binary OR target,
two raw logits, final-output supervision and best validation class-1 micro F1.
Windows/Python3.8, existing Torch1.10.1/CUDA11.3, batch1, patch256, workers0.

Decisions delegated by the user:

- Use the existing local LEVIR V6 checkpoint as full-model initialization,
  strict loading and SHA256/provenance report; no downloads or silent partial
  loading. The local artifact's original download source remains unverified.
- Training only: probability0.5 selects a foreground-anchored crop, otherwise
  the original uniform random crop. Keep each original pair once per epoch.
  Empty-mask pairs fall back to uniform crops and are never discarded.
  Try at most10 crops to reach0.001 changed fraction over valid pixels;
  retain the best positive candidate if this target is impossible.
- Loss: configurable CE or CE+class1 soft Dice. Main new recipe uses class
  weights[1,4], CE coefficient1, Dice coefficient1, smoothing1. These are
  starting choices, not estimated from validation or test data.
- Validation grid/labels/F1 stay unchanged. Validation loss uses sufficient
  statistics over valid pixels; expose plain CE separately from the configured
  objective so weighted CE+Dice is not confused with the old CE curve.
- Preserve old CE/uniform defaults in the core config and normalize missing
  fields when comparing old resume configs. A direct train.py start will use
  a new improved JSON, with separate ablation files for reproducibility.

Tasks and interfaces:

- [x] Loss: tests first; `losses.py`: BinaryChangeLoss/build_loss,
  ValidationLossMeter. Hand-calculated CE+Dice, padding, empty foreground,
  finite gradients, class weights and streaming evaluation equivalence.
- [x] Sampling: tests first; extend ChangeDataset with
  positive_crop_probability/min_change_fraction/positive_crop_attempts.
  Test sparse changes, empty pairs, aligned augmentation, deterministic val,
  bounded retry, and preservation of the original RNG sequence when p=0.
- [x] Integrate: loss config and validation, optional criterion in trainer,
  sampling statistics, old-config migration and stochastic resume regression.
  Existing pretrained loader is reused unchanged.
- [x] Configs/default/docs: pretrained-only, +sampling, +weightedCE,
  +Dice main recipe, explicit baseline and10-update smoke; plot labels describe
  the selected objective. Separate result directories for every recipe.
- [x] Run complete CPU suite, actual V6/pretrained smoke10 updates plus a
  bounded resume and inference check. Record real counts/timings/memory and
  limits. Perform independent code review before completion.

Review focus: weighted CE normalization, Dice without padding, sparse-positive
fallback, no change to validation pixel distribution, exact resume RNG,
legacy checkpoints, loss labels on figures, and strict pretrained provenance.

Execution uses the current workspace: no root Git repository exists, so
root Git worktree/commit operations do not apply. Upstream stays unchanged.

Verified:68/68 CPU tests; V6 GPU10 successful updates plus1 resumed update;
strict373/373 pretrained entries; original-resolution inference and correctly
labeled objective plot. Full training of the new recipe was not started.
Independent read-only review found no material defect. See
improved_training_verification.md for actual scope and zero-F1 smoke result.

Ruling: preserve the user's plot_history.py default pointing to U-Net; pass
--history explicitly for new ChangeFormer curves. Only objective labeling was
changed in that script. Changing this default would disturb the user's current
U-Net plotting workflow without being necessary for the approved direction.
