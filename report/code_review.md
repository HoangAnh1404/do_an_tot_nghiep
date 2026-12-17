# Independent review and resolution — 2026-10-25

An independent read-only agent reviewed all new source modules, configurations
and tests against the user requirements. No original repository was modified.
It found two material issues; no other material defect was reported.

1. An interrupted epoch could have successful optimizer updates before a
   checkpoint and only AMP overflows after resume. Scheduler advancement used
   the suffix update count and differed from uninterrupted execution. The
   trainer now persists and accumulates `updates_in_epoch`. Regression
   `test_resume_scheduler_remembers_updates_before_all_overflow_suffix`
   first reproduced a scheduler state mismatch, then passed after the fix.
2. The demo's 24 MiB raw-image allowance expanded to 32 MiB of base64 before
   JSON overhead, exceeding its request cap. The envelope cap is now 33 MiB,
   with the original raw-byte cap preserved. The boundary regression first
   failed on the old cap and then passed.

An additional end-to-end test compares an interrupted/resumed run with an
uninterrupted run using actual random crops, augmentation, dropout and AdamW.
Model tensors, optimizer tensors, scheduler and final counters match exactly.
This small test uses temporary synthetic images and a tiny model to isolate
resume logic; it is separate from actual ChangeFormer/S2Looking smoke runs.

After these fixes, a fresh complete run passed 45 tests (4.535 seconds).
`results/unit_tests.log` preserves that run; final verification may overwrite
it with a later complete run. PyTorch's upstream interpolation warning and a
first-scheduler-step warning in the simulated overflow/resume edge were
observed. The latter test verifies final schedule equality explicitly.
