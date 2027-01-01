# Release-candidate 11 review: bug log

Append-only. One entry per bug, written only once its fix is verified (a test that fails
without the fix and passes with it, or the command output before and after), and committed and
pushed together with that fix.
The tenth round of the big polishing step, started at 910a638b (v0.10.7, 2027-01-01), after rounds
1 to 9 (`RC2_BUG_LOG.md` to `RC10_BUG_LOG.md`). Its scope is round 9's, since that round found eight
bugs there that an ordinary user would have met: the trace tools, and the scripts that turn an
application's data into parameters. Levels and reach are those of `RC6_BUG_LOG.md`: S1 (wrong
results, lost data, or a secret in a file that is shared) and S2 (a crash, a hang, or a valid run
refused) are fixed and stand here; S3 and S4 are only listed, in `RC11_MINOR.md`. Every fix was
attacked before its push by an agent that neither found the bug nor wrote the fix, and again after
each mending. A fix that moves a published number is not here until the user has accepted it.

## 1. `aeiou-params safetensors` refused a file with a tensor of a dtype it did not list

- **Level:** S2, rare
- **Where:** builder/aeiou/params.py: `safetensors_table`, `DTYPE_BYTES` (removed)
- **Found by:** Round 10's kits finder, saving a tensor of each dtype with safetensors 0.8
- **Defect:** A tensor of C64, F8_E4M3FNUZ, F8_E5M2FNUZ, F8_E8M0, or F4 gave "unknown dtype" and
  no table, though the width looked up was used for nothing: the bytes come from data_offsets.
- **Fix:** The lookup and its list are gone. A split tensor of a dtype narrower than a byte
  whose ranks' parts are not whole bytes is refused with the uneven ones.
- **Evidence:** `test_params.py::test_safetensors_takes_every_dtype` fails without the fix and
  passes with it; files of the five dtypes written by safetensors 0.8 give tables at tp 1 and 4;
  17 other files' tables are the same to the byte as v0.10.7's.

## 2. `aeiou-params safetensors` refused a file with a tensor of no rows

- **Level:** S2, rare
- **Where:** builder/aeiou/params.py: `safetensors_table`
- **Found by:** Round 10's attacker of 30d6d336, with torch.zeros(0, 8) saved by safetensors 0.8
- **Defect:** A tensor of shape [0, 8] gave "0 bytes do not divide into 0 rows" and no table at
  any --tp and split, where shapes [0] and [8, 0] were taken.
- **Fix:** A tensor of no rows and no bytes is taken; split by row it has no pieces. Bytes in no
  rows are still refused.
- **Evidence:** `test_params.py::test_safetensors_takes_a_tensor_of_no_rows` fails without the
  fix and passes with it. Over 1,950 combinations of shape, name, width, and tp only shapes of
  no rows differ from before; such a table passes `check`, and its run's fingerprint is its dry
  run's.
