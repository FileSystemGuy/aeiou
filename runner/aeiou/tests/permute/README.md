# The `permute` goldens

`ior_lfsr.json`: IOR's `u_lfsr_range_init(n, seed)` then `u_lfsr_range_step` called over and over,
from IOR e4e4578's `src/utilities-rand.c` unchanged, for the eighteen `(n, seed)` pairs in
`gold.c`, past n where the case is small enough so that the next permutation, seeded from the
generator's state, is held too. Made by

```
gcc -O2 -o gold gold.c ior/src/utilities-rand.c && ./gold > full.json
```

then condensed: a case of at most 600 values kept whole, a larger one as its `count`, its first
32 (`head`), the value at chosen indices (`at`, among them n − 1, n, n + 1), the `sum` of every
value, and `weighted`, the sum of (k + 1) × value k modulo 2^61. `contract42.rs` holds the
runner's `permute::ior_lfsr` to every number here.
