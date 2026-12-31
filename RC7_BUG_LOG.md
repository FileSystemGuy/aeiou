# Release-candidate 7 review: bug log

Append-only. One entry per bug, written only once its fix is verified (a test that fails
without the fix and passes with it, or the command output before and after), and committed and
pushed together with that fix.
The sixth round of the big polishing step, started at 10d6960b (v0.10.3, 2026-12-31), after rounds
1 to 5 (`RC2_BUG_LOG.md` to `RC6_BUG_LOG.md`). The trace tools and the kits were looked at first,
then the code earlier rounds had covered least. Levels and reach are those of `RC6_BUG_LOG.md`: S1
(wrong results, lost data, or a secret in a file that is shared) and S2 (a crash, a hang, or a valid
run refused) are fixed and stand here; S3 and S4 are only listed, in `RC7_MINOR.md`. New in this
round: every fix was attacked before its push by an agent that neither found the bug nor wrote the
fix, and again after each mending, until it found no S1 or S2 worth holding the push for. A fix that
moves a published number is not here until the user has accepted it.

## 1. aeiou-header under a noexec or full TMPDIR failed with the loader's message alone

- **Level:** S2, rare
- **Where:** runner/aeiou/src/formats.rs (run_header_tool), man/aeiou-header.1.md,
  DESIGN_REVIEW.md
- **Found by:** Release tarball under a noexec tmpfs, round 6 (data)
- **Defect:** The release's one-file tool unpacks its libraries into $TMPDIR at each start;
  under a noexec /tmp no HDF5 dataset could be written, and the error named neither the
  directory nor a remedy.
- **Fix:** An exit past the tool's own 1 and 2 says to set TMPDIR to a directory with 200 MB
  free, not noexec; the man page has it.
- **Evidence:** header_tool_output_is_split_and_checked with stand-ins exiting 1, 2, 127, 255:
  red before, green after; by hand the release's tool on a noexec tmpfs and tmpfs of 1 and 60
  MiB (said) and 100 to 200 MiB (written).

## 2. aeiou-trace capture kept a URL's password that has a / in it

- **Level:** S1, rare
- **Where:** runner/interpose/src/secret.rs (passwords)
- **Found by:** Adversarial review of the first fix, round 6 (data)
- **Defect:** The host was ended at the first /, so s3://KEY:SEC/RET@BUCKET and
  http://user:p/w@host were kept whole in capture.json.
- **Fix:** What stands before that / is no host unless it reads as a port; then all up to the
  last @ is the password.
- **Evidence:** New cases of a_signed_url_keeps_its_object_and_loses_what_signs_it (the old code
  not run on them; the adversary showed v0.10.3 keeping both); by hand, a capture's argv and
  endpoint.
