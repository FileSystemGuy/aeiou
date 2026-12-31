# Release-candidate 6 review: bug log

Append-only. One entry per bug, written only once its fix is verified (a test that fails
without the fix and passes with it, or the command output before and after), and committed and
pushed together with that fix.
The fifth round of the big polishing step, started at abb3bb5e (v0.10.2, 2026-12-30), after rounds
1 to 4 (`RC2_BUG_LOG.md` to `RC5_BUG_LOG.md`). New in this round: each bug has a level, S1 (wrong
results or lost data), S2 (a crash, a hang, or a valid run refused), S3 (misleading), or S4
(cosmetic), and a reach, common (an ordinary user meets it) or rare. S1 and S2 are fixed and stand
here; S3 and S4 are only listed, in `RC6_MINOR.md`. The documented paths were looked at first, as a
user of the release's tarball takes them, then the code rounds 1 to 4 changed. A fix that moves a
published number is not here until the user has accepted it.

## 1. The B200 kit's check passed a G4_DIR root cannot write in, and floor-g4 failed hours later

- **Level:** S2, common
- **Where:** workloads/kvcache/lmcache-local-disk/kit/b200.sh (check, takes)
- **Found by:** A walk through B200.md on a stand-in node, asking what a real NFS mount does
- **Defect:** An NFS export makes root nobody unless it says no_root_squash; the check asked
  only that G4_DIR is a directory, and floor-g4 failed on its first mkdir about 4.6 hours into
  an unattended `all`.
- **Fix:** `check` and `all` make and remove a directory in G3_DIR, and in G4_DIR while floor-g4
  is to come; the message names root_squash.
- **Evidence:** The new test failed for both tiers (exit 0, or no word of G4_DIR) and passes;
  the squash is stood for by a directory of mode 555, not tried on a real export. test_b200.py
  passes whole.

## 2. The B200 kit's check never asked whether HF_HOME can take the model it is to fetch

- **Level:** S2, rare
- **Where:** workloads/kvcache/lmcache-local-disk/kit/b200.sh (checks), B200.md
- **Found by:** The same walk
- **Defect:** A model not held is fetched by the first engine start, about 110 GB; a full or
  read-only HF_HOME passed the check and every engine phase failed.
- **Fix:** The check fails when the nearest directory there is cannot be written, or, for the
  kit's model, has under 110 GB free; B200.md states the room. The models' place is HF_HUB_CACHE
  where that is set, else HF_HOME's hub, a link followed.
- **Evidence:** The new test failed (exit 0) and passes for no room, no right to write, and a
  model already held.
