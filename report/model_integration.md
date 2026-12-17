# Official ChangeFormerV6 integration

Verified locally on 2026-10-25 with `D:\Code\envs\changeformer\python.exe` (Python 3.8, PyTorch 1.10.1+cu113, timm 0.4.12). All verification in this report uses CPU with two Torch threads. GPU validation belongs to the project smoke run.

## Model contract

`urbanchange.models.build_model(config)` accepts the model mapping, for example:

```python
model = build_model({
    "name": "changeformer_v6", "repo": "ChangeFormer",
    "embed_dim": 256, "n_class": 2,
})
logits = model(image_a, image_b)
```

`ChangeFormerAdapter` instantiates the actual `ChangeFormer/models/ChangeFormer.py:ChangeFormerV6`, with `input_nc=3`, `output_nc=2`, and `decoder_softmax=False`. The official implementation returns five multiscale predictions; the adapter returns `outputs[-1]` and checks `[B, 2, H, W]`. It neither replaces the architecture nor applies softmax to logits. The instantiated default model has **41,026,674 parameters** and **373 state entries**.

Inputs are matching floating point `[B, 3, H, W]` tensors, with common dtype/device and positive batch size. Height and width must be multiples of 32 and at least 32. Batch-one 32-pixel inference works in evaluation mode; upstream BatchNorm means training a batch of one at the smallest patch can fail at 1x1 features, so practical training should use larger patches. Repository paths resolve relative to this project. Upstream absolute imports require the name `models`; an existing unrelated package with that name causes a clear error and is preserved.

`build_model({"name": "unet_ef", "base_channels": 32, "n_class": 2})` builds `UNetEarlyFusion`: six concatenated input channels, GroupNorm, four downsampling levels, skip connections, and two raw output channels. This optional baseline initializes from scratch. It does not impersonate ChangeFormer.

## Checkpoint loading

`load_weights(model, path, report_path=None, allow_partial=False)` loads onto CPU first and returns a serializable report with SHA-256, wrapper, exact source-to-target mapping, compatible keys, missing keys, unexpected keys, shape mismatches, ambiguities, status, and counts. `WeightLoadError` exposes the same report through `.report`; a requested JSON report is written on compatibility failure before raising. Failed compatibility checks do not mutate the model. On an error, the `loaded` list/count denotes compatible candidate tensors; status `error` means they were not applied.

Known nested wrappers: `state_dict`, `model_state_dict`, `model_G_state_dict` (official training checkpoint), `model`, and `net_G`. Leading `module.`, `model.`, and `net_G.` prefixes are normalized repeatedly on both checkpoint and adapter keys. Explicit encoder mapping recognizes `backbone.*`, `encoder.*`, or raw `patch_embed*`/`block*`/`norm*` keys as `Tenc_x2.*`. Matching uses complete keys, never fuzzy suffix matching. Partial loading must be requested explicitly; it permits missing/unexpected keys for encoder pretraining. Shape mismatches, ambiguous aliases, and zero matches always raise, including in partial mode.

## Existing local LEVIR checkpoint

Inspected without downloading or overwriting:

| Property | Observed value |
| --- | --- |
| Path | `ChangeFormer/checkpoints/ChangeFormer_LEVIR/best_ckpt.pt` |
| Size | 492,671,152 bytes |
| SHA-256 | `db0dd783c3c3f27d02f55f24fa8199d2b2b47c422c7f7bd2e4d96e2fa65d69f2` |
| Wrapper | `model_G_state_dict` |
| Other top-level keys | `epoch_id`, `best_val_acc`, `best_epoch_id`, `optimizer_G_state_dict`, `exp_lr_scheduler_G_state_dict` |
| Epoch / best epoch | 176 / 176 |
| Stored `best_val_acc` | 0.949472298102283; recorded checkpoint metadata, not a new evaluation |
| Strict compatibility | 373 loaded, 0 missing, 0 unexpected, 0 shape mismatches |
| Pretrained CPU inference | `[1,3,32,32]` pair -> finite `[1,2,32,32]` logits |

The adjacent `log.txt` records a 2021-12-29 LEVIR run with `ChangeFormerV6`, embedding dimension 256, two classes, and 256-pixel patches. The local upstream README recommends a V6 LEVIR release checkpoint in this directory. These local records and exact compatibility support the checkpoint's intended use, but **do not independently prove the local binary's download origin or match to a published release checksum**. The SHA-256 above identifies this inspected local artifact. The stored metric is not re-labeled as performance on this project's urban data.

## Verification

Tests were written before production modules; the first run failed because `urbanchange.models` did not exist. Inspection then revealed the official `model_G_state_dict` wrapper; its regression test failed before support was added. The CPU contract suite covers real official final-output equivalence, invalid paired inputs, namespace collision protection, a batch-one U-Net backward pass, wrapped/prefixed loading, explicit encoder matching, strict incompleteness, shape mismatch diagnostics/report persistence, duplicate aliases, and zero-match rejection.

Command: `D:\Code\envs\changeformer\python.exe -m unittest discover -s tests -p test_models.py -v`.

Result: **13 model/weight contract tests passed**. A subsequent complete `unittest discover -s tests -v` run passed all **36 tests** then present, in 3.637 seconds.

The official decoder emits PyTorch's existing bilinear `align_corners` warning during forward. No upstream file was changed to suppress it. No third-party repository files were edited by this integration.
