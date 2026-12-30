# Release-candidate 4 review: bug log

Append-only. One entry per bug, written only once its fix is verified (a test that fails
without the fix and passes with it, or the command output before and after), and committed and
pushed together with that fix.
The third round of the big polishing step, started at 29f2a403 (2026-12-29), after rounds 1 and
2 (`RC2_BUG_LOG.md`, `RC3_BUG_LOG.md`); `aeiou-datagen`, the deprecated Python writer, is out of
scope except where other code depends on it. Each entry: where, how it was found, what was
wrong, the fix, and the evidence, so the work can be replayed. A fix that moves a published
number is not here until the user has accepted it.

## 1. A phase's CPU left out its first op

- **Where:** run.rs, ActorState::record and switch_phase; REFERENCE 12
- **Found by:** A run of one large write a phase, its CPU against getrusage's.
- **Defect:** The thread's time was given to the next phase only once that phase's first op had
  completed, so the op's CPU and the making of its bytes went to the phase before, or to none on
  a sub-actor's thread. A phase of one 128 MiB write showed 0 s, the open before it 0.24 s.
- **Fix:** The switch is made as the op is about to be issued (ActorState::enter), at every
  place a thread issues one: an actor, a trace lane, a timeline lane, the ops around a timeline.
- **Evidence:** a_phase_s_first_op_is_in_its_cpu, alone and in a parallel: failed before, passes
  after.

## 2. The bytes made for a trace's grouped writes were in no count under the thread backends

- **Where:** run.rs, Runner::trace_group
- **Found by:** The same trace under four backends, fill compared with the bytes written.
- **Defect:** Each member of a submit group makes its bytes on a thread with a state of its own,
  whose statistics were dropped: fill 0 under sync and posix-aio, 8 MiB under io_uring and
  libaio.
- **Fix:** The member's statistics are merged into its lane's, its phase's CPU with them.
- **Evidence:** a_groups_writes_are_in_the_bytes_made, five backends: failed before, passes
  after.
