# Deviations

Changes from the plan or the pre-registration, each logged when it happens.

## D1 (2026-12-04): training moves to another PC with a newer GPU

- **What changed:** the plan named the RTX 3050 (6 GB) for every step. The owner decided that QLoRA training, and the
  steps after it, run on another PC with a newer GPU. Its model and VRAM will be recorded here, from the run log's
  `gpu` and VRAM fields, when the first run there starts.
- **The new GPU (2026-12-04, setup check, before any model run on it):** NVIDIA GeForce RTX 5050 Laptop GPU, compute
  capability 12.0, 8151 MiB total and 7910 MiB free per `nvidia-smi` with no process on the GPU. torch reports
  7.93 GiB total and 6.90 GiB free after creating its CUDA context. Driver 621.47 (CUDA 13.5), Windows 11 26H2.
  - Locked stack: torch 2.15.0+cu134 sees CUDA and reports bf16 support. bitsandbytes 0.50.2 loads its CUDA 13.2
    build (`libbitsandbytes_cuda132.dll`, no prebuilt 13.4 binary), as noted in the plan for the RTX 3050.
  - An NF4 quantise and dequantise round trip, and a `Linear4bit` NF4 forward pass, ran on the GPU without error.
- **Owner decision on the open question below (2026-12-04, before any test run):** B0, B3 and Q all run on test on
  the RTX 5050.
- **Hardware check (owner decision, 2026-12-04):** B0 is run once more on dev on the RTX 5050 and reported next to the
  RTX 3050 number. This is descriptive only. B0 stays the base comparator whatever the result, and the RTX 3050 dev
  results stay the ones of record.
- **Already run on the RTX 3050:**
  - the smoke test;
  - B0 and B3 on dev, at commit `47592fa`;
  - the base comparator, B0, which is fixed in the README.

  These results are not re-run, except for the descriptive B0 dev hardware check above.
- **Unchanged:** the pre-registration (prompt, decoding, 4-bit NF4 with bf16 compute, QLoRA settings, selection and
  decision rules), the pins in `uv.lock` and the data hashes.
- **Effects to report with the results:**
  - **Timing and VRAM:** these are hardware-specific. Numbers from the two machines are reported separately and not
    compared as if they came from one machine.
  - **Numerical differences:** greedy decoding with 4-bit kernels can produce slightly different outputs on
    different GPUs. Base dev scores came from the RTX 3050, and Q's dev scores will come from the new GPU.
- **Question for the owner, before any test run (answered above):** which machine runs B0, B3 and Q on test. Running
  all three on the same GPU keeps the paired comparison free of any hardware difference.

## D2 (2026-12-04): training used shared system memory on the RTX 5050

- **What happened:** the plan says an out-of-memory error stops the run, with no silent fallback. Neither training run
  ran out of memory, but both peaked at 8.504 GiB of reserved VRAM, above the GPU's 7.933 GiB. On Windows (WDDM) the
  driver then places the excess in shared system memory rather than failing. Peak *allocated* memory was 3.999 GiB,
  so the excess is the PyTorch allocator's cache, not memory the model used.
- **How the batch size was chosen:** per-device batch 2 × accumulation 8 (effective batch 16, as pre-registered). In
  20-step smoke runs, batch 4 × 4 reserved 8.139 GiB and batch 2 × 8 reserved 5.939 GiB, so batch 2 was chosen. The
  smoke runs didn't reach the full runs' peak.
- **Observed effect, on time:** epoch 1 at lr 1e-4 took 6,502.5 s (about 19 s per step). Each of the other three
  epochs took 1,915.8 to 1,921.4 s (about 5.6 s per step). The slow epoch is consistent with shared-memory use, but
  the cause isn't proven. Training times are therefore not comparable across the two learning rates.
- **Effect on results:** none expected, since shared memory changes where data sits, not the computation. This is
  not verified. Both runs completed, and all four candidates were scored with 0 invalid outputs.
- **Inference is unaffected:** every dev scoring run peaked at 3.027 GiB reserved or less.
- **Nothing was re-run.**
