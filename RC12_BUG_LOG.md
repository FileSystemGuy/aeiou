# Release-candidate 12 review: bug log

Append-only. One entry per bug, written only once its fix is verified (a test that fails
without the fix and passes with it, or the command output before and after), and committed and
pushed together with that fix.
The eleventh round of the big polishing step, started on v0.10.8 (2027-01-01) and the digest change after it, after rounds
1 to 10 (`RC2_BUG_LOG.md` to `RC11_BUG_LOG.md`). Its scope is round 10's, since that round found five
bugs there that an ordinary user would have met: the trace tools, and the scripts that turn an
application's data into parameters. Levels and reach are those of `RC6_BUG_LOG.md`: S1 (wrong
results, lost data, or a secret in a file that is shared) and S2 (a crash, a hang, or a valid run
refused) are fixed and stand here; S3 and S4 are only listed, in `RC12_MINOR.md`. Every fix was
attacked before its push by an agent that neither found the bug nor wrote the fix, and again after
each mending. A fix that moves a published number is not here until the user has accepted it.

## 1. A case's `[[constraints]]` was dropped without a word, and a run that should not pass exited 0

- **Level:** S1, rare
- **Where:** builder/aeiou/lock.py, make_lock
- **Found by:** Round 11's kits finder, on two cases that differ by the one letter
- **Defect:** `aeiou-params lock` read `[[constraint]]` and `[[run]]`'s `ast` and `params` and
  checked no other key. A criterion written `[[constraints]]` was in no lock, so the run judged
  nothing. A `[[run]]`'s misspelled `params` and an attribute written below `[[run]]` were lost
  the same way.
- **Fix:** lock.check_case_keys refuses a `[[run]]` key but `ast` and `params`; a list or table
  whose name begins with `constrain`, or is a slip of `constraint` and has an `expr`; and
  `[[runs]]` with an `ast` or `params`. Any other top-level key is still the case's own.
- **Evidence:** Test test_what_a_case_says_and_no_lock_would_hold_is_refused, 11 cases, each of
  which v0.10.8 locks without a word; test_a_cases_own_attributes_are_its_own holds what must
  still pass. The 38 committed locks are byte for byte the same.

## 2. A job that reads some files several times a pass had its true number of passes refused

- **Level:** S2, common
- **Where:** runner/aeiou/src/digest.rs, passes_shown
- **Found by:** The attacker of 3d20e432, on torch DataLoader traces
- **Defect:** Where files were not read evenly, the least number of passes was the most-read
  file's count less one, or the greedy passes. With files validated on several times an epoch
  beside those trained on, 3 epochs were refused: "the trace shows 8 full passes over the set; 3
  is fewer". A DistributedSampler's padding did the same.
- **Fix:** Unless the passes are all of one length, the least number is no more than the
  least-read file's count. So some traces lose it, and a false 1 is taken there: epochs that
  each stop after another part of the set, one traced rank of a DistributedSampler, a set with
  one file read once more. Left: full validations before training and after each half epoch, of
  more than half as many files as are trained on, still refuse the truth.
- **Evidence:** Test files_read_several_times_a_pass_raise_no_least_number_of_passes, failing
  before. Real traces of validation (Parquet, npz) and of 4 padded ranks now take the truth and
  refuse one less. Of 797 kept traces 25 changed, each only in this number; no verdict moved.
