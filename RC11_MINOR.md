# Release-candidate 11 review: minor findings, listed and not fixed

The S3 (misleading) and S4 (cosmetic) findings of the tenth round (`RC11_BUG_LOG.md`; the levels are
`RC6_BUG_LOG.md`'s), started 2027-01-01 on v0.10.7, the trace tools and the scripts that make
parameters only, for the user to pick from, with the S1 and S2 left on purpose, first. Those of
`RC10_MINOR.md` and the lists before it that no round has fixed still stand. Reach: common, an ordinary
user meets it, or rare. One that is fixed is struck through, with its commit.

## S1 and S2, left with the reason
- ~~S1 common, `digest`: a training set of which each open reads many places but not the whole file in its
  order is still a `within` site, as in v0.10.7, and its true selection and passes are refused: a few
  columns of Parquet files, whole Parquet files of many column chunks read on threads, `.h5` files of many
  datasets, zip members read shuffled, LZW TIFFs, `torch.load(mmap=True)`. Since this round the site's note
  says that selection, order, and epochs are not asked. The cure proposed is a design change, for the
  user: a `within` site over two files or more answers the set's questions beside its own.~~ Built 2027-01-01, RC12.
- S1 rare, `digest`: near the half of the rule of `RC11_BUG_LOG.md` 3, two captures of one program can get
  different verdicts (`iter_batches` of 10 columns in 3 row groups: a set in 4 runs of 13, and exact
  then), and `compare` of them says DIFFERENT.
- ~~S1, the KV fit's shared prompt is a judgement: a false length can still be taken where contexts have one
  fixed size and are edited, where one edited session is forked to several ids, where a trace has two
  prompts, or where two sessions have 50 cuts or more to one length and too few others cut to theirs; and none is taken where fewer than four sessions go back to it. The line printed says which,
  and `--main-prefix N` states it. The corpus's own 511 blocks rest on 134 cuts, 133 of them in one of its
  sessions: for the refit of the growth model.~~ Asked for, not judged, since 2027-01-01, RC13; that the corpus's own 511 rest on those cuts still stands.
- S1 rare, export: a file opened `O_RDWR|O_CREAT` whose name another process removes or renames before the
  first read shows its bytes stays in `creates`, as in v0.10.7. So does one that `mv tmp state.json` covers
  where no earlier call names it (§13 says so). Use `--clean-namespaces` on a copy.
- S2 rare, export: a `mkdir`, `unlink`, `rename`, `symlink`, `chmod`, or `sync` of an unrelated path in
  flight still puts a log of before in doubt: each can make or take away a name.
- S2 rare, replay: readers that loop over `cur/` while a publisher does `mv cur cur.old; mv new cur` (§13).
- S2, an object log with a multipart upload whose parts came out of order is refused (V18, a stated limit).

## aeiou-trace: capture, metrics, digest
- ~~S3 common: on a terminal the interview asks a `within` site over many files "How many queries will the
  benchmark run?" before its note, which is only in the report, has been seen.~~ Built 2027-01-01, RC12.
- S3 common: `rsync -a`: each temporary name `.NAME.XXXXXX` is a template of its own, so the copy is no bulk
  write, and the site of the final names says "no data moved".
- ~~S3 rare: a job that resumes and goes on saving in one trace, with no rename to a final name, has its
  checkpoints `keyed` or `output` (read from the rule, not run).~~ Common, run, and S1: fixed 2027-01-01, `RC12_BUG_LOG.md` 8.
- S4: the extension `.h5` is taken for a field, `samples-{a:05}.h{b}`.

## aeiou-trace: export and replay
- S3 rare: in an object store, another's key that the trace takes by a server-side copy or a bulk delete is
  not in the trace file: a prefix with such a key runs with the WARNING, where v0.10.7 refused it. So does
  one that is there with some of the person's keys missing, with no word.
- S3 rare: the marker key `dir/` that pyarrow writes is not in `creates`, and `--clean-namespaces` leaves it.
- S4 common: replayed in place, a directory the trace made that holds a symbolic link of the program's is
  refused, as documented, and the message does not say that a link is what stays.

## Scripts that make parameters
- S3 common: `parquet_stream`'s README and format class call `pre_buffer` on "the default": so in pyarrow
  25.0.1, which they name, but `ParquetFile` has it off in 24.0.0 and 23.0.1, where one shard of 4 row
  groups is read in 9 reads for the plan's 2, the same bytes.
- S3: `agentx.py life` reads the AgentX corpus's form only: a prompt trace of one's own stops with a KeyError
  and gives no `life_s`, which every KV case needs, and no guide says what to do.
- S3 rare: `heldout.py point --trace` stops with a TypeError on a null `in_tokens`, which the format allows.
- S3 rare: `hops.py --params` drops the remainder of queries by threads without a word (10 on 8: 8).
- S3 rare: `aeiou-params safetensors --column` cuts a fused mixture-of-experts tensor by expert, where an engine
  cuts within each: the bytes are right, their places and the number of reads are not.
- ~~S3 rare: `b200_load.py --trace` prints the line on the shared prompt, which names `--main-prefix`, and has no such
  option: state it to `trees.py fit --main-prefix N` and give `b200_load.py` that `--fit`.~~ It has the option since 2027-01-01, RC13.
