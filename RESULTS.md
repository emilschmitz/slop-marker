Results for every run will be saved here. 
Try to be consistent with the key metric as much as you can.
You can put many metrics in there too.

MD TABLE (MAKE THIS NICE)
RUN NO, KEY METRIC, APPROACH TAKEN/CHANGES FROM LAST RUN

## Experiment Ledger

Append-only rule: add new rows at the bottom. Do not rewrite old rows; use a
later row to correct or supersede an earlier interpretation.

| Run | Date (UTC) | Kaggle version | Status | Key metric | Change from previous run | Result / readout | Evidence |
| ---: | --- | ---: | --- | --- | --- | --- | --- |
| 1 | 2026-05-14 | 5 | Error | n/a | First Kaggle CLI script/kernel run using dataset-hosted training script. | Failed during import: upgrading torch created a CUDA major-version mismatch with installed torchvision. | `kaggle/output/v5/slop-marker-training.log` |
| 2 | 2026-05-14 | 6 | Error | n/a | Removed `evaluate`/`sklearn` metric path, avoided torch upgrade, disabled W&B args when secret was missing. | Got past the prior import failure, loaded the HF dataset, then failed tokenization because some text cells were not strings. Also showed P100 compatibility warnings for the active torch build. | `kaggle/output/v6/slop-marker-training.log` |
| 3 | 2026-05-14 | 7 | Superseded | n/a | Coerced text cells to strings and pinned `torch==2.6.0`; removed unused torchvision/torchaudio. | Submitted and observed running, then superseded by run 4 to add better progress logging. | `kaggle/last_status.txt` |
| 4 | 2026-05-14 | 8 | Running | pending | Added timestamped progress logs, command durations, Python/Torch/CUDA/GPU readout, dataset split sizes, label counts, train/eval metrics, and export timings. | Current active run is `KernelWorkerStatus.RUNNING`; Kaggle CLI has not returned partial logs while active. | `kaggle/last_status.txt` |
| 5 | 2026-05-14 | 9 | Blocked before submit | n/a | Prepared faster experiment-loop config: 12k train rows, 3k validation rows, 1 epoch, max length 256, batch size 32. | Script dataset published, but Kaggle rejected kernel push because the account already has 2 active GPU sessions. Will submit when a GPU slot frees. | Kaggle CLI push output |
| 6 | 2026-05-14 | 8 | Complete | eval F1 `0.99947` | Full 3-epoch run completed with detailed progress logs. | Validation metrics: accuracy `0.99909`, precision `0.99894`, recall `1.00000`, F1 `0.99947`, eval loss `0.00230`. Train loss `0.00657`. Export and quantization succeeded; extension zip downloaded. | `kaggle/output/current/slop-marker-training.log`, `kaggle/output/current/minilm-ai-detector-extension-model.zip` |
| 7 | 2026-05-14 | 9 | Running | pending | Submitted fast comparison config: 12k train rows, 3k validation rows, 1 epoch, max length 256, batch size 32, 2-hour timeout. | Waiting for Kaggle result. This is meant to test whether a much cheaper run gets close to the full-run metric. | `kaggle/last_status.txt` |
