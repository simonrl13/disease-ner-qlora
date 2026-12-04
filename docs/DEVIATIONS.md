# Deviations

Changes from the plan or the pre-registration, each logged when it happens.

## D1 (2026-12-04): training moves to another PC with a newer GPU

- **What changed:** the plan named the RTX 3050 (6 GB) for every step. The owner decided that QLoRA training, and the
  steps after it, run on another PC with a newer GPU. Its model and VRAM will be recorded here, from the run log's
  `gpu` and VRAM fields, when the first run there starts.
- **Already run on the RTX 3050:**
  - the smoke test;
  - B0 and B3 on dev, at commit `47592fa`;
  - the base comparator, B0, which is fixed in the README.

  These results are not re-run.
- **Unchanged:** the pre-registration (prompt, decoding, 4-bit NF4 with bf16 compute, QLoRA settings, selection and
  decision rules), the pins in `uv.lock` and the data hashes.
- **Effects to report with the results:**
  - **Timing and VRAM:** these are hardware-specific. Numbers from the two machines are reported separately and not
    compared as if they came from one machine.
  - **Numerical differences:** greedy decoding with 4-bit kernels can produce slightly different outputs on
    different GPUs. Base dev scores came from the RTX 3050, and Q's dev scores will come from the new GPU.
- **Open question for the owner, before any test run:** which machine runs B0, B3 and Q on test. Running all three on
  the same GPU keeps the paired comparison free of any hardware difference.
