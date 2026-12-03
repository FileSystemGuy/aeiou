# `five-tensors`: a case of `safetensors_load`, not measured

Its kind is not settled. `params.json` holds the values `safetensors_load`'s defaults held until
2026-10-23, when the model's shards and tensor table and the deployment's `tp` became required
(`DESIGN_REVIEW.md` §3.78 points 1 and 4). They are placeholders, not measured: a five-tensor
stand-in in two 5 GiB shards, no model's table behind it, and there is no capture. The
abstract's calls were traced on the example case `gpt2-random`. This case keeps the old
configuration in the catalog and gives it a lock to run until a use case, a real model's table
made by `aeiou-params safetensors` from its shards and served at its `tp`, replaces it.

## Characteristics

At 1 replica, `tp` 8 (`shape.json`, seeds 1 to 3): eight GPU actors each read three 4 KiB JSON
files and two 5 GiB shards (10 GiB for `aeiou datagen` to write), taking a 1/8 slice of two
column-parallel tensors, one piece per row of two row-parallel ones (4,096 rows of 4 KiB and
8,192 of 16 KiB a rank), and a 16 KiB replicated tensor whole: 98,728 ops, 98,408 of them reads,
nearly all the small strided row pieces (read requests and runs 16 KiB); 1.7 GiB read, nothing
written, nothing re-read.

Generated beside it: the measured shape, [`shape.json`](shape.json); the abstract in prose at
these parameters, [`DESCRIPTION.md`](DESCRIPTION.md); every case side by side,
[`CATALOG.md`](../../../../CATALOG.md).

## Fidelity

**Kind.** Unsettled: placeholders, neither an example nor a use case. It waits for a real
model's tensor table, made by `aeiou-params safetensors` from its shards and served at its `tp`,
to replace it as a use case (`DESIGN_REVIEW.md` §3.78), and for the tensor-parallel touches to be
traced on a GPU host (§3.47, deferred 2026-10-02).

**Evidence.** None of its own: no capture, no model behind the table. The calls are those traced
on the example `gpt2-random` (2026-10-01); the row and column slicing it exercises is the draft's,
not traced.

**Matches.** Nothing is claimed for these values beyond the calls `gpt2-random` checks.

**Reproducibility.** No draws: the same 98,728 ops at every seed (`stable`, nothing `moving`);
`runner/aeiou/tests/golden.rs` holds its fingerprint.

**Comparability.** Operation-level in form, but its values are not a job; results at them compare
nothing real.

**Limits.** Everything the mechanism's README lists, and the table itself: two 5 GiB shards of
five tensors with 96 KiB headers are no model's.

One replica (`--replicas 1`) at `tp` 8, eight GPUs: ranks 0 to 7 each take their slices. The mechanism's README
(`../../README.md`) says what the abstract models.
