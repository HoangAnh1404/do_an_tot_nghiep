# S2Looking data reconnaissance

The source dataset is `data/S2Looking`. It has separate `train`, `val`, and `test` directories. Each contains `Image1`, `Image2`, `label1`, `label2`, and an existing premerged `label` directory. The original images and annotations were read without modification. `data/__MACOSX`, `.DS_Store`, and AppleDouble files beginning `._` are excluded from discovery.

| Split | Image1 | Image2 | label1 | label2 | Existing label |
| --- | ---: | ---: | ---: | ---: | ---: |
| train | 3,500 | 3,500 | 3,500 | 3,500 | 3,500 |
| val | 500 | 500 | 500 | 500 | 500 |
| test | 1,000 | 1,000 | 1,000 | 1,000 | 1,000 |

The filenames match exactly across all five directories within each split, with zero unmatched files. Filenames have numeric stems and `.png` extensions. There is no filename overlap between train, validation, and test. The implementation pairs case-insensitive stems, rejects duplicate stems across extensions, rejects incomplete pairs, and rejects IDs shared by splits.

Nine manually sampled pairs (three per split) were 1024 by 1024 pixels. Both temporal images are RGB uint8. `label1` and `label2` are RGB uint8, with blue `[0, 0, 255]` and red `[255, 0, 0]` foreground respectively and black background. Some annotations are completely empty. Existing premerged masks are grayscale uint8 with values 0 and 255. A first-channel-only decoder would miss blue label1 changes. The implemented foreground rule is any nonzero RGB channel; alpha is ignored. Allowed annotation channel values are 0, 1, and 255, including decoded palette colors.

The binary target is the logical union of label1 and label2. In the nine inspected pairs this equals the existing premerged mask pixel for pixel. The sampled validation annotations overlap (1,782, 5,902, and 740 pixels), so addition or exclusive-or would be wrong.

| Split | Manually inspected ID | Union foreground fraction |
| --- | --- | ---: |
| train | 1 | 0.00109005 |
| train | 3249 | 0.01008987 |
| train | 998 | 0.00882626 |
| val | 1001 | 0.01137066 |
| val | 3308 | 0.02731609 |
| val | 999 | 0.00334358 |
| test | 1008 | 0.00129890 |
| test | 3229 | 0.02119637 |
| test | 992 | 0.01512718 |

These sample fractions describe those pairs only; they are not whole-dataset class frequencies. The quick audit checks every source pair's filenames and image headers but decodes only three selected pixel pairs per split. Full pixel auditing is available explicitly and was not run on the source dataset.

Existing checkpoint paths are `ChangeFormer/checkpoints/ChangeFormer_LEVIR/best_ckpt.pt` and `ChangeFormer/checkpoints/ChangeFormer_LEVIR/last_ckpt.pt`, each 492,671,152 bytes. Reconnaissance did not deserialize these checkpoints.

Data regression tests were written before implementation. The initial run failed because the package/data implementation did not exist. After implementation, all ten data tests pass under the supplied Python 3.8 environment. They cover colored overlapping masks, alpha/palette behavior, invalid mask values, dimension mismatch, metadata exclusions, case-insensitive folders, duplicate/missing IDs, split leakage, deterministic evaluation grids, padded validity, tensor normalization, aligned random training crops/augmentation, and audit artifacts.

Reproduce the focused verification with:

```powershell
& D:\Code\envs\changeformer\python.exe -m unittest discover -s tests -p test_data.py -v
```

The completed quick audit took 180.68 seconds and checked 5,000 pairs, meaning 20,000 image/annotation headers. It decoded nine selected pairs for pixel statistics, plus their nine optional premerged masks for equality checks. All source pair headers agreed on dimensions; minimum height and width were both 1,024 pixels. Counts exactly matched the expected 3,500/500/1,000 split. Every one of the nine automatically sampled unions matched its existing premerged mask. Automatically selected IDs were train `1`, `3248`, `998`; val `1001`, `3305`, `999`; and test `1008`, `3225`, `992`. The initial manual sample and the automated audit use slightly different middle-index rounding, which explains the different middle IDs.

The audit's machine-readable results, complete 5,000-row pairing manifest, and nine illustrative contact sheets are written to `results/data_audit/`. Pixel statistics are sampled; this run did not compute whole-dataset foreground frequencies or scan all source pixels.
