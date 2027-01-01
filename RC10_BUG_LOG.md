# Release-candidate 10 review: bug log

Append-only. One entry per bug, written only once its fix is verified (a test that fails
without the fix and passes with it, or the command output before and after), and committed and
pushed together with that fix.
The ninth round of the big polishing step, started at dc2e9fd0 (v0.10.6, 2027-01-01), after rounds
1 to 8 (`RC2_BUG_LOG.md` to `RC9_BUG_LOG.md`). Its scope is round 8's, since that round found eleven
bugs there that an ordinary user would have met: the trace tools, and the scripts that turn an
application's data into parameters. Levels and reach are those of `RC6_BUG_LOG.md`: S1 (wrong
results, lost data, or a secret in a file that is shared) and S2 (a crash, a hang, or a valid run
refused) are fixed and stand here; S3 and S4 are only listed, in `RC10_MINOR.md`. Every fix was
attacked before its push by an agent that neither found the bug nor wrote the fix, and again after
each mending. A fix that moves a published number is not here until the user has accepted it.

## 1. aeiou-params safetensors refused a vocabulary its --tp does not divide, which vLLM serves

- **Level:** S2, common
- **Where:** `builder/aeiou/params.py` (`safetensors_table`); aeiou-params(1),
  `builder/REFERENCE.md`, safetensors-load's README
- **Found by:** Tables of small models saved by transformers: a vocabulary of 49,155, and a
  Llama with one token added.
- **Defect:** Every split tensor had to divide by `--tp`, but vLLM pads the vocabulary's rows to
  a multiple of 64 and its last ranks read fewer, so such a model got no table at any usual
  degree.
- **Fix:** The token embedding and the LM head, known by name, are taken where `--tp` divides
  the padded rows, and stderr gives vLLM's rows rank by rank beside the plan's equal parts.
  Whisper's `decoder.embed_tokens`, told from OPT's by the encoder beside it, is whole on every
  rank in vLLM: refused as before, and named on stderr where `--tp` divides it. Every other
  uneven tensor is refused as before.
- **Evidence:** test_safetensors_takes_a_vocabulary_the_tp_degree_does_not_divide and
  test_safetensors_does_not_take_a_speech_decoder_s_embedding_for_a_split_vocabulary fail before
  and pass after; the ranks' total is vLLM 0.30's own loader's for models of 260 and 32,001
  tokens.

## 2. aeiou-params safetensors counted a model twice where its directory holds it twice

- **Level:** S1, rare
- **Where:** `builder/aeiou/params.py` (`model_twice`); aeiou-params(1), `builder/REFERENCE.md`
- **Found by:** A glob over a directory with the sharded files and consolidated.safetensors.
- **Defect:** Both copies went into the table, 68.79 MiB planned for 34.28, with exit 0 and
  nothing on stderr.
- **Fix:** Files the index does not name that hold the same tensors by name and shape, or
  consolidated*.safetensors that does by shape, are refused beside the others, since vLLM 0.30
  and transformers read different ones. The message gives the `--column` and `--row` Mistral's
  names need. Files that hold other tensors are counted as before, and stderr says so.
- **Evidence:** test_safetensors_refuses_a_model_given_twice fails before and passes after; with
  the options as the message gives them the plan of a consolidated file at tp 2 is vLLM's
  loader's to the byte, 36,312,064.
