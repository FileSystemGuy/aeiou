# WGRulesToDo.md

What the MLPerf Storage WG's `Rules.md` (in the WG's repository, not this one) will need to say
once the KV-cache workload's comparability changes. A list to write from, not rules: nothing here
is in force. This file is WG process (`PROJECT_BRIEF.md` §8). Started 2026-11-27 at the user's
request, from the debate recorded in `DESIGN_REVIEW.md` §3.100, the note "Task scheduling that
follows KV residency" and what follows it; each entry says whether it was agreed in that debate,
is proposed, or is open. Nothing below is built.

## 1. Comparability is declared per workload

1. Every workload states which of two kinds of comparability it has, and every published result
   states it too. *(Agreed 2026-11-27.)*
   - **Operation-level** (training, checkpointing): every system under test receives the same
     POSIX operations; the run's fingerprint is known before the run and equal across
     submissions.
   - **Demand-level** (the KV-cache workload on vLLM with LMCache): every system under test
     receives the same sessions; the operations follow from the application's own reaction to
     the order in which the storage completes them.
2. For a demand-level workload, CLOSED means the session trees are fixed for every submitter:
   the sessions, their arrival times, every turn's prompt and its keys, the think and tool
   times. *(Agreed.)*
3. The line between application and solution does not move. What an unmodified application does
   in reaction to timing is the application's; the interposition test stands as written.
   *(Agreed.)*
4. What may follow the run, and nothing else: which tier holds a chunk when it is asked for, and
   so the loads, the repeated stores, and the unlinks. *(Proposed.)*
5. What never follows the run: the demand. No timeout, retry, dropped store, or routing on
   observed queue depth is modelled; each is an invalid run or a reported number. *(Agreed.)*
6. Results of an operation-level workload and of a demand-level workload are never compared with
   one another, nor are byte or operation counts between two submissions of a demand-level
   workload. *(Proposed.)*
7. A run under a backend other than the one the abstract declares remains another workload.
   *(Unchanged; restated.)*

## 2. The score of a demand-level workload

8. The score is the load: the number N of session roots (main-line sessions, each with its
   sub-agents) the system carries at the required SLA. *(Agreed.)*
9. N counts session roots, not users. How many session roots a user has is left to the reader of
   the results; the rules give no conversion. *(Agreed.)*
10. Stated limit: the session mix assumes independent arrivals. Session roots of one user may be
    correlated (bursts, a shared project prompt); the corpus the workload is fitted to cannot
    show it. *(Agreed as a limit to state.)*
11. Session *i* is the same session at every N. *(Proposed.)*
12. The SLA is on the user-visible latency of a turn (from the user's input to the answer, the
    stalls of its sub-agents inside it), at a percentile and a threshold the WG fixes; never on
    each load. **The percentile and threshold are open.** *(The form agreed; the values open.)*
13. Several runs at a load point; the point counts only if every run passes. **The number of
    runs is open.** *(Agreed in form.)*
14. A difference in N smaller than the spread between runs is not a difference. **The step
    between load points and how the spread is stated are open.**
15. Open: how long a load point runs and what part of it is measured (the plan of the present
    case is 51.9 hours); whether the application side is fixed or engines scale with N.

## 3. What a submission of a demand-level workload contains

16. The demand's fingerprint, known before the run, equal for every submission at that N.
    *(Agreed.)*
17. The run's log of the order of the events that touch shared cache state. *(Agreed.)*
18. The result of replaying that log in a dry run: the same operations as the run issued. The
    replay is part of every submission run, not optional and not once for a group of runs; an
    exploration run may leave it out. The reviewer can repeat it from the log. *(Agreed.)*
19. The zero-latency plan of the same case and seed, the ideal-storage reference the run's
    latency is measured against. Never a comparison of operation order. *(Agreed.)*

## 4. When a run is invalid

20. The storage does not return a chunk the benchmark's books hold. *(As now.)*
21. A request finds missing a chunk the run stored earlier: the case's lowest tier is sized to
    hold the run, so this is a mis-sized case. *(Agreed 2026-11-27.)* On a directory several
    servers share this holds no longer, another server's eviction being legitimate; it stands
    for a server's own directory. *(Decided 2026-11-29.)*
22. A would-be drop (staging past its size). *(Decided 2026-11-14.)*
23. The benchmark host's own lateness past its limit, and, once caches are shared across hosts,
    the coordination's latency past its limit. **The limits are to be set again**, the host's
    timing now moving which operations issue and not only when. *(Open.)*
24. Session arrivals are on absolute time; a run whose lag passes the ceiling did not carry the
    load. *(As now; restated.)*

## 5. What a run reports beside the score

25. The times the rule "G2 has no room, so nothing is loaded" fired, and the tokens each would
    recompute. *(Agreed. Recompute's time is reported since 2026-12-04; ~~the count and the tokens
    need a counter statement in the contract, deferred the same day~~ the count and the tokens
    reported the same day, contract 0.39's `count`: `result.count.g2_no_room`,
    `result.count.recompute_tokens`, each from time zero and in the judged window.)*
26. The time requests waited at admission for HBM blocks held by loads in flight. *(Agreed, a
    diagnostic.)*
27. The run's loads and stores per tier beside the zero-latency plan's. *(Proposed.)*

## 6. What is legitimate for a solution

28. A solution's timing shapes the workload it receives (which loads finish first decides what
    is asked next), as in production. This is permitted and is to be said outright. *(Agreed.)*
29. Open: whether any ordering of completions is out of bounds. None is named so far.

## 7. The benchmark host

30. A demand-level workload depends more on the machine running the benchmark than an
    operation-level one does (a cost accepted with regret, 2026-11-27). The rules need minimum
    host requirements and the gates of item 23. *(Open.)*

## 8. What the application side is

31. The workload is vLLM with LMCache at stated versions, its tier sizes, slots, and model fixed
    by the WG; a submitter chooses none of them. *(As decided before; restated.)*
32. Another inference framework is another abstract and another workload, not compared with
    this one. *(Agreed.)*

## 9. Changing these rules

33. "Never learn from the run" is weakened by one input, the order of the events that touch
    shared cache state. It is weakened further only on clear and present evidence that the gain
    in fidelity justifies it. *(Agreed.)*

## 10. Undecided in the design, to be added when decided

34. ~~For a cache shared by engines on several hosts: whether the benchmark's coordinator orders
    its events or the storage's own answer to `stat` decides a hit.~~ *(Decided 2026-11-29:
    the storage's answer to `stat` decides, as in the application. To write: a second thing
    that may follow the run beside item 4's; which answers are a gate, a stale answer among
    them; the limit on the hosts' clock skew. Not built.)*
36. The size of a run is given in replicas (a data-parallel replica in training, an engine in
    inference); TP and PP are fixed per case by the WG; every result states GPUs, the shape,
    and the accelerator; a count of GPUs at TP × PP above 1 is not comparable with an earlier
    round's. *(Decided 2026-11-29, not built; brief item 85.)*
37. ~~One simulated node a physical benchmark host for a workload whose nodes share a cache
    through the storage, GPUs a node fixed per system.~~ A benchmark host plays at least one
    node or one model copy, whichever is larger, and as many as it keeps up with: the
    submitter chooses, the submission states it with the count of clients the storage saw, and
    a host running late makes the run invalid. GPUs a node, TP, and PP are the case's, fixed by
    the WG; a submitter gives the case, the number of copies, and the hosts. *(Decided
    2026-12-01, not built.)*
38. LMCache 0.5.5 on a directory several servers share keeps counting a chunk another server
    unlinked and retries its unlink about once a second while above its watermark (captured
    2026-11-29). Whether the workload issues those failed unlinks, which ties it to that
    version's behaviour, or leaves them out and says so. *(Decided 2026-11-29 for now: issued,
    as the application does, behind a case parameter; the WG may revisit.)*
39. On a shared directory an answer of the storage is judged after the run against the merged
    logs of every host: legal when some order of the calls explains it, the hosts' clock skew
    allowed for. A stale answer is legal within a window the WG fixes, counted and reported,
    and beyond it the run is invalid; 60 s proposed (the Linux NFS client's default `acdirmax`),
    so that no mount without caching is forced. The space a shared directory needs is the sum
    of its servers' capacities. *(Decided 2026-11-29 in form; the window's value the WG's.)*
    *(Built 2026-12-02, brief item 84's stage 3: `aeiou run --stale-window SECS`, default 60, an
    identity option a lock pins; every name judged, a private directory's by its own host, so a
    chunk found missing there is an illegal answer, item 21's gate.)*
40. Each tier's meaning is the workload's: G3 a directory each LMCache server writes alone
    (its names carry the server's index), G4 one directory every server writes. A submitter
    chooses only where each tier's directory lives (aggregated node-local flash may hold G4),
    and the submission states that placement. A configuration with other tiers is another case
    the WG publishes. *(Decided 2026-12-01, not built.)*
41. Every KV case states its model and whether it is a mixture of experts (`dense` or `moe`),
    and every result prints it beside the GPU shape; an MoE model's engines step in lockstep,
    which the workload does not model, a stated limit. *(Decided 2026-12-01, not built.)*
42. The time between the fill of a state (brief item 59: a KV tier's files at time zero) and the
    run is the submitter's, and the report gives it (the fill's start and end, the gap to time
    zero and to W). Whether the rules require a minimum, cap it, or ask the submitter to state that
    the system's background work (dedupe, compaction, erasure-code conversion, tiering by age) was
    idle: a file's age counts from the fill, so the gap ages every file alike and moves what an
    age-based tiering policy does. A snapshot restored in place of `aeiou datagen`'s reset cannot
    be seen by aeiou. *(Raised 2026-12-04, the value the WG's.)*
43. A submission starts with every client's caches dropped (`aeiou run`'s default since
    2026-12-04); `--no-drop-caches` is a run that started warm and is not a submission. What a drop
    cannot reach (`fscache`, NFSv4 client state) needs a remount, which the rules should require
    or not. *(Raised 2026-12-04.)*
44. A state on storage that not every host sees (G3 on node-local flash) is made and reset by the
    hosts that will run it, in the same ranks; a run on others is refused. *(Decided 2026-12-04,
    a consequence of item 40.)*
45. The SLA is a case's constraint on the time to first token of the judged requests (those
    whose start on the demand clock lies in the measured window): the upper bound of a
    confidence interval for its percentile, distribution-free, at most a threshold
    (`result.group.ttft.p99_c95_s <= T`). **The threshold T, the percentile, and the confidence
    are the WG's**: the Scout case carries p99, 95 %, and a placeholder of 4.0 s (the demand's own
    prefill takes about 1.9 s at p99 on ideal storage). The bound assumes independent requests
    and is somewhat optimistic; item 47 offsets it. *(Decided 2026-12-03 in form, item 12's values
    with it; built 2026-12-04.)*
46. α, compute's share of T: a case's load an engine (`sessions_copy`) is the largest whose
    time to first token on ideal storage (the dry run's floor) is at the SLA's percentile under α ×
    T, so storage is given the rest and a system fails when its storage, not compute, takes the
    percentile past T. **α is the WG's**, 0.5 to start; the catalog's check holds every case to it
    in CI, and every run reports the floor and the check. *(Decided 2026-12-03; built 2026-12-04.)*
47. A load point is k runs at the WG's one seed, each from the canonical state the reset gives,
    and it passes only if all k pass; each run's percentile, the spread, and the lateness share
    are reported, and the driver checks the k are one point by the report's `identity` (workload
    id, demand, seed, scale, hosts, the state's manifest). **k is the WG's**, 3 proposed. The k
    runs' requests are not pooled to reach a count: they repeat the same demand. *(Decided
    2026-12-03; the driver's, item 13 in form.)*
48. A submission runs the one published seed. An audit may run a seed not disclosed, since a
    published demand could be tuned to (chunks known to be hot placed ahead); the rules should
    reserve it, say who chooses it and when, and that it costs nearly a full refill of the state.
    *(Decided 2026-12-03 as the design's; the rule the WG's.)*
49. The run's results directory (`--results`) is shared by every host and apart from the system
    under test, checked by every host at the gate (a sentinel linked across, `EXDEV` apart, the
    same device refused, the same mount source a warning): a system may manage node-local storage
    every host sees, so no host is assumed to have storage of its own outside it. One export
    mounted twice under paths a server hides is left to review. *(Decided and built 2026-12-03;
    the WG's existing results rule, made a check.)*
50. The host's lateness on the judged requests (a request's ops' issue less their planned
    readiness, summed) is held at the percentile under a fraction f of T, a constraint whose
    failure makes the run invalid, not a run that did not pass (`late_p99_s <= f × T`, the Scout
    case 5 %); its share of the requests' latency is reported. **f is the WG's.** *(Decided
    2026-12-03; built 2026-12-04; item 23's host limit for this workload.)*
51. A turn's latency (item 12's form) is reported, not judged: from the human's input to the
    first token of the turn's last request, the decodes, sub-agents, and tool times between in
    it, each turn judged by its start, `result.group.turn.*`; a turn the cut at W + M leaves open
    is not counted and the count of them is reported (`result.group.turn.open`), since dropping
    them leans the turns toward short ones near the window's end. The SLA stays on each request's
    time to first token (item 45). Whether the rules judge a turn too, and at what, is the WG's.
    *(Decided 2026-12-04, contract 0.39; built.)*
52. A minimum run size for a load point, at least four engines (replicas) a run: one engine's
    judged requests come from a few hundred sessions, and its p99 at the SLA rests on whether a
    huge prefill (a compaction of hundreds of thousands of tokens) lands in its window and blocks
    the requests behind it, so on ideal storage a one-engine run of the B200 Scout case at its
    calibrated load fails T in about 8 % of seeds, and a run of four or more in none (twelve seeds,
    `DESIGN_REVIEW.md` §3.100, "Scout's variance, and the case moved to B200"); ~~none~~ since the
    case's recalibration to 140 sessions (the note "Brief item 71's held-out check rerun, and a
    table's top point"), a run of four in about 5 % of the combinations of its twelve seeds and a
    run of six in none, so four is at the edge ~~and the minimum's number is the WG's to set~~;
    since item 83 (e) (2026-12-05, the note "Item 83 (e) ported", the knob still 140) a run of four
    in none of the 495 combinations, one engine still in 8 %. The minimum's number is the WG's to set. The SLA is judged
    over the whole run's requests, every host's pooled, never host by host. Also the WG's: the
    calibration rule itself (a case's knob the largest load whose floor over twelve seeds pooled,
    at the SLA's percentile and its 95 % bound, is under α × T), which puts the floor at α × T's
    edge by design, and the reference accelerator and precision (B200, FP8, the user's interim
    choice), with constants that are a roofline until measured. *(Raised 2026-12-04; not decided.)*
35. Whether a prompt is built from its own agent's earlier prompts alone (the corpus supports
    it: under 0.4 % of blocks come from another branch).

54. Preconditioning: a device that holds only the benchmark's data (a node's local NVMe as G3,
    say) is preconditioned before datagen, for example by writing its capacity twice as SNIA's
    solid-state performance test specification does, since a fresh SSD writes faster than one in
    steady state and datagen writes the state at time zero without the churn of a long history.
    A large shared system is not preconditioned: the benchmark's data is a small part of it.
    *(Proposed 2026-12-25; not decided; brief items 89 and 97 (h).)*
55. A demand-level workload judged by paired gates (brief item 97 (a); `DESIGN_REVIEW.md`
    §3.100, "Pass and fail criteria"): a request's added latency against its TTFT planned on
    ideal storage at the same seed and parameters; efficiency against recompute, the p99 of added
    latency no worse than the p99 of the value of the tokens it loaded, and no request past a cap
    the rules fix from outside the system (a client's timeout, or a human's patience); scored on
    every engine's requests pooled. The absolute floor is the WG's calibration fact, never judged
    in a submission. With the steady-state start (item 97 (b)): W at least the load's time to turn
    the working set over once, a submitter allowed to lengthen W with M and the demand unchanged,
    and a run invalid when its paired measures over M's two halves disagree beyond their noise.
    *(Decided in the design 2026-12-26, not built; the cap's value and the minimum sample are the
    WG's.)*

## 11. Callouts (hooks), any workload

Added 2026-12-14 (`DESIGN_REVIEW.md` §3.100, "Contract 0.41 proposed", P1′; brief item 88). Not
about the KV workload alone: any abstract may name a hook.

53. Whether a submission may bind a command of its own to an abstract's hook (`aeiou run --hook
    NAME=COMMAND`): a vendor's sync, cache drop, or find in place of the generic one. The command
    runs where the abstract's hook stands, its time counted in its phase, and is recorded in the
    run's identity and report with its SHA-256, so a result with an override is never taken for
    one without. Open for the WG: in which divisions an override is admitted (CLOSED: none, as
    every system under test must see the same operations and a command's own I/O is unseen by
    the runner; OPEN: perhaps, as IO500 admits an external find that meets its specification);
    whether its source must be published with the result, as IO500's rules 14 and 15 require of
    a find; and what a hook's command may not do (touch the data of a later phase, which no
    rule but review can see). *(Raised 2026-12-14; not decided.)*

