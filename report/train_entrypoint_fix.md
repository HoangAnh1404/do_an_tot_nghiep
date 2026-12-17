# Direct train.py execution

The user reproduced `ImportError: attempted relative import with no known
parent package` by running the file path directly in the VS Code terminal.
The original file was a library module with relative imports and no execution
guard; the project CLI had been its only training entrypoint.

`src/urbanchange/train.py` now resolves the workspace from its own path and
sets the package context when executed as a file. Its guarded `main()` calls
the existing training CLI with `configs/changeformer_train.json` as the
default. Explicit `--config`, `--resume`, `--run-dir` and `--max-updates`
continue through that same CLI. Importing the file does not start training.
No model, dataset, optimizer or checkpoint behavior was changed.

Four new regression tests first reproduced the import failure and then passed.
They exercise execution from an unrelated working directory, default config,
explicit config/resume/overrides, help, and non-main loading. Full training is
replaced at its boundary in these tests to avoid starting a long CUDA job.
The complete suite passed 49 tests in 4.452 seconds; log:
`results/train_entrypoint_tests.log`. A separate real process ran the absolute
file path with `--help` from `D:\Code` successfully. No long training was run.

With the changeformer environment selected in VS Code, use Run Python File in
Terminal, or from the project root:

```powershell
python src/urbanchange/train.py
```

That command uses the existing CUDA/100-epoch configuration. The previously
observed Windows commit/cuDNN issue is a separate environment constraint;
this fix resolves direct execution and does not claim to resolve that issue.
