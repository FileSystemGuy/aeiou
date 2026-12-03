# `rgb256-rows`: a case of `hdf5_map`, untraced

Its kind is not settled. `params.json` holds the values `hdf5_map`'s defaults held until
2026-10-22, when the job's values and the model's on a GPU became required (`DESIGN_REVIEW.md`
§3.78 points 1 and 4). They are placeholders: not measured, and untraced. No run of the
application (h5py under a PyTorch DataLoader) stands behind them, and there is no capture. The case keeps the
mechanism in the catalog and gives its abstract a lock to run until a traced example case
replaces it (`PROJECT_BRIEF.md` §6 item 36).

## Characteristics

- 1,000,000 rows of 192 KiB, 512 to a container: 1,954 containers of about 96 MiB, 183 GiB in
  one directory; batch 32, 8 workers each 2 batches ahead, 500 steps of 105 ms.
- 192,000 ops a GPU (`shape.json`, measured by dry run at 1 replica): 16,000 opens, fstats, and
  closes, 144,000 reads (per sample eight metadata reads of 8 to 544 bytes and one row of
  192 KiB); 3.0 GiB read, nothing written. Requests and runs of 192 KiB, random across
  containers; metadata 0.33 ops a data op; about 1% of the bytes re-read.

The whole abstract at these parameters, in prose: `DESCRIPTION.md`.

Generated beside it: the measured shape, [`shape.json`](shape.json); the abstract in prose at these parameters, [`DESCRIPTION.md`](DESCRIPTION.md); every case side by side, [`CATALOG.md`](../../../../../CATALOG.md).

## Fidelity

**Kind.** Unsettled, at 1 replica: placeholders, neither an example nor a use case.

**Evidence.** None of its own: no capture, no job. The reader's calls are the format class's,
read off an strace of h5py on 2026-09-30 (`../../README.md`); the application is untraced.

**Matches.** As the mechanism's: the container files are held to h5py by
`builder/tests/test_formats.py`; nothing is held to a run of the application.

**Reproducibility.** As the mechanism's; `shape.json` is `stable` across seeds 1, 2, and 3,
nothing `moving`.

**Comparability.** Operation-level, by the fingerprint and the lock's workload id.

**Limits.** The values are placeholders, never measured, and the application is untraced. It
waits for `PROJECT_BRIEF.md` §6 item 36: a kit (h5py under a PyTorch `DataLoader`), a capture,
and an example case fitted to it, which replaces this one.

## Running it

One GPU (`--replicas 1`). The mechanism's README (`../../README.md`) says what the abstract models.
