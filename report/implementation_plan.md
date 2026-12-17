# Implementation plan — 2026-10-25

Goal: binary building change (new OR demolished), official ChangeFormerV6,
direct access to original S2Looking with on-demand 256px patches.

The user supplied the binding specification and explicitly authorized choosing
remaining details and implementing without a design approval pause.

Architecture: `src/urbanchange` owns data, audit, model adapters, training,
metrics, tiled inference, visualization and local demo. `ChangeFormer/` stays
third party, including the user's existing changes. JSON configs use real
booleans; unittest avoids installing a test runner. No root git repository
exists, so branch/worktree/commit steps do not apply to these new root files.

Global constraints: Python 3.8 / Windows PowerShell; preserve PyTorch/CUDA;
batch 1, workers 0, final 2-channel logits, CE on long binary targets;
val chooses best class-1 F1; test is a separate command; bounded runs only.

- [x] Data: verify filenames across all splits; sample mask colors, headers,
  overlap and union; tests for mask union, paired transforms and fixed grid.
  Files: data.py, audit.py, tests/test_data.py.
- [x] Model: read official V6; adapter selects final output; explicit strict
  weight reports and provenance; tests with wrappers and mismatches.
  Files: models.py, weights.py, tests/test_models.py.
- [x] Training: AMP/AdamW/accumulation, deterministic sampler, complete resume
  state, val-only selection and bounded 10-update actual-model smoke.
  Files: config.py, environment.py, train.py, tests/test_training.py.
- [x] Evaluation: global confusion counts; fixed nonoverlap tiles with valid
  extents; original-resolution PNGs and labeled error visualizations.
  Files: metrics.py, inference.py, visualize.py, tests/test_inference.py.
- [x] After ChangeFormer works: separate early-fusion U-Net using same data
  and evaluator. A short bounded forward/backward check, not a comparison run.
- [x] CLI, configs, PowerShell runner, local browser demo using shared
  inference, README and evidence report; final independent code review.

Review focus: colored masks (red vs blue); padding at arbitrary dimensions;
partial accumulation windows; AMP overflow vs scheduler updates; resume at
optimizer boundaries within an epoch; incompatible/pretrained checkpoints;
mixed-model or altered-config resume; demo uploaded image validation.

Decisions: stdlib local HTTP demo instead of adding Streamlit to this old
environment; JSON configuration; mean=std=[0.5,0.5,0.5] as upstream CD code;
no disk patch cache. All scores from smoke runs must be labeled as smoke and
must never be presented as trained S2Looking benchmark results.

Execution record: data audit5000 headers/9 pixel pairs; actual ChangeFormer
CPU256 smoke10 updates plus1 resumed update; full-image val/prediction exports;
actual-model localhost HTTP POST; U-Net CPU256 smoke2 updates and val export.
GPU training remains blocked by measured Windows commit exhaustion; no
environment/driver/security-policy modification attempted. PowerShell runner
is supplied, but current Execution Policy blocks .ps1; direct Python commands
are verified. The source root has no AGENTS.md or root Git repository.
Independent review found2 issues, both fixed with RED-to-GREEN regressions;
see code_review.md and verification.md for evidence and exact scope.
