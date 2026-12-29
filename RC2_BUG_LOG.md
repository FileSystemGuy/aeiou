# Release-candidate 2 review: bug log

Append-only. One entry per bug, written only once its fix is verified (a test that fails
without the fix and passes with it, or the command output before and after), and committed and
pushed together with that fix.
The review started at tag `pre-rc2-review` (eaf84f4, 2026-12-29); `aeiou-datagen`, the
deprecated Python writer, is out of scope except where other code depends on it. Each entry:
where, how it was found, what was wrong, the fix, and the evidence, so the work can be replayed
from the tag. A fix that moves a published number is not here until the user has accepted it.

## 1. `b200.sh all` always stopped after a passed `b200.sh check`

- **Where:** `workloads/kvcache/lmcache-local-disk/kit/b200.sh`, `check` and `all`; the stand-in
  `aeiou-trace` of `builder/tests/test_b200.py`.
- **Found by:** review of the B200 kit, its documented order run against a stand-in node.
- **Defect:** the check captures `true` into `OUT/check/cap`, and `aeiou-trace capture` refuses a
  directory that is not empty. Only `all` marked the check done, so `check` and then `all`, the
  order B200.md gives, checked twice and ended "the checks failed: nothing started". The tests'
  stand-in took any directory, which hid it.
- **Fix:** the check removes its own earlier capture and marks itself done; every `all` takes it
  again. The stand-ins now refuse what the real tools refuse.
- **Evidence:** `test_a_check_and_then_all_runs_every_phase` fails with the old script ("an eBPF
  capture of true failed", "nothing started") and passes with the new; test_b200.py: 16 passed.
