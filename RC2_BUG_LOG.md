# Release-candidate 2 review: bug log

Append-only. One entry per bug, written only once its fix is verified (a test that fails
without the fix and passes with it, or the command output before and after), and committed and
pushed together with that fix.
The review started at tag `pre-rc2-review` (eaf84f4, 2026-12-29); `aeiou-datagen`, the
deprecated Python writer, is out of scope except where other code depends on it. Each entry:
where, how it was found, what was wrong, the fix, and the evidence, so the work can be replayed
from the tag. A fix that moves a published number is not here until the user has accepted it.
