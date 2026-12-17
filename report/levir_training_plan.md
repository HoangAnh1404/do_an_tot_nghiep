# LEVIR-CD training integration — 2026-12-01

Use the clarified extracted directory data/LEVIR_CD. All637 paired headers
checked: train445, val64, test128, RGB A/B and L label,1024x1024; split IDs disjoint.
Nine sampled masks contain0/255. Ignore unrelated BIT_LEVIR/PAM-pretrain folders.

- [x] Add explicit single-label mapping, preserving S2Looking OR semantics.
  dem=None internally; Dataset metadata collates; manifest has three source files.
- [x] Audit single-label mode with correct LEVIR counts and foreground meaning.
- [x] Isolated random-initialized V6/CE train and smoke configs; no task-trained
  LEVIR/BIT/PAM checkpoint. Batch1, patch256, AMP, workers0, AdamW1e-4, seed2026.
- [x] Tests first: labels/splits/audit/manifest/resume and disk preflight. New
  configs require2GiB before creating run files; existing configs default0.
- [x] Run unit tests, bounded GPU10-update smoke, resume one update and inference.
- [x] Exact PowerShell commands and verification report. No full training/test.

Disk initially filled during extraction; no source files were changed then.
User freed space; current free16.6GiB permits retaining smoke checkpoints.
Keep train.py default unchanged; explicit config selects LEVIR. New experiment
uses ordinary CE and uniform random crops to establish an interpretable baseline.

Verified:95tests pass includingCUDA; audit637headers/9pixel pairs; actual V6
10updates plus1resumed update, complete checkpoints, independent val_1 tiled
inference1048576pixels and binary PNG. Full run directory remains uncreated.
