# Application records

What `aeiou-trace digest` knows about the applications whose traces it reads (`DESIGN_REVIEW.md`
§3.88). A person who uses a product may not know its storage design; the digest recognizes the
product from the paths in the trace, asks "is this X, and which version?", asks only the few
options of X that change its storage workload, and fills from the record what a short trace
cannot show. Every fact a record supplies is recorded in the digest as an assertion with the
record as its provenance, weaker than the owner's own answer, and is checked against the trace
like any answer: the trace always wins.

One directory per application, named as a user would pick it from a list, lowercase and
hyphenated. Inside:

- `application.toml`: what does not change across versions. `name` (the directory's), `display`,
  `kind` (`library`, `service`, `managed`, `program`, defined in `attributes.toml`), `summary`, `home`,
  `source` (the repository), `signatures` (globs matched against each path under the trace's
  root and against its part after any `/`, so `__*_*.distcp` matches a shard at any depth; `*`
  crosses `/`; any match identifies the application; with several matched, the one whose
  signatures match a path of the most templates is offered first, ties by name), `mechanisms`
  (the catalog mechanisms it maps to, as `category/[class/]mechanism`), and an optional
  `version_form`, said with the version question when the product's versions are not dotted
  numbers, and how to answer as one (IO500's `io500-sc26_v4` is `26.4`; pfind, which has no
  releases, is its commit's date). An application with no path of its own to tell it by
  (pfind makes none, md-workbench's are too plain) has `signatures = []` and is picked from
  the list or stated with `--application`.
- `<version>.toml`, one per version range the facts were read for, named by the lowest version
  it covers (`2.5.toml`): `from` (the file's stem), optional `until` (exclusive), `read` (the
  date), `sources` (what was read), then `[[option]]` entries, each a question with `choices`,
  an optional `default`, its `source` and `confidence`, and `blind_spots`, a table from a choice
  to the blind spot it causes (`attributes.toml`); `[[blind_spot]]` entries that hold whatever
  the options; and `[[assert]]` entries, what the record answers for the digest: a `template`
  glob (matched against the paths of a template), either `fact` and `value` or `question` and
  `answer` in the digest's own vocabulary (facts `candidates`, `passes`, `keys`, `requests`,
  `size`, `keep`, `writers`, `values:<field>`; questions `selection`, `size`, `order`, `origin`,
  `reuse`, `skew`, `memory`, `dependency`, `label`, each with its two candidates, see
  `aeiou-trace(1)`), an optional `kind` (`set` or `within`) where the template's reads may be two sites that
  both have what it answers, a `note`, the `source` and `confidence`, and an optional
  `when = { option = "...", choice = "..." }`.

The digest picks the record whose range contains the version the person names (`3`, `3.0`, and
`3.0.0` are one version); with none, it
takes the nearest lower record and every one of its assertions becomes a suggestion the person
confirms rather than a fact it records. `runner/aeiou/tests/applications.rs` walks every record.
The directory is built into `aeiou-trace` (`runner/aeiou/build.rs`, since 2026-10-31), so a
record added here is in the next build; `--applications DIR` points the digest at another tree,
to try a record before it is built in.
