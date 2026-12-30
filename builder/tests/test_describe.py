"""The describer's distribution prose (builder/aeiou/describe.py)."""

from aeiou import describe


def test_a_clamp_past_both_percentiles_moves_both():
    # The runner clamps every draw to [min, max] (eval.rs `clamp`), so a bound beyond both
    # percentiles moves both: the range is never printed inverted.
    d = describe.Describer({"name": "t", "params": {}, "actors": {}}, {}, 1)
    assert d.dist({"normal": {"mean": 1000, "sd": 10, "max": 500}}, "bytes") == \
        "normal, mean 1,000 bytes, standard deviation 10 bytes (5th and 95th percentiles both 500 bytes), clamped to at most 500 bytes"
    assert d.dist({"lognormal": {"median": 100, "sigma": 1, "min": 1000}}, "bytes") == \
        "lognormal, median 100 bytes, σ 1 (5th and 95th percentiles both 1,000 bytes), clamped to at least 1,000 bytes"
    # A bound between the percentiles moves only the one beyond it.
    assert d.dist({"normal": {"mean": 1000, "sd": 10, "min": 995}}, "bytes") == \
        "normal, mean 1,000 bytes, standard deviation 10 bytes (5th–95th percentile 995 bytes to 1,016 bytes), clamped to at least 995 bytes"
    # min above max: the runner raises to min, then lowers to max.
    assert d.dist({"normal": {"mean": 1000, "sd": 10, "min": 2000, "max": 1500}}, "bytes").startswith(
        "normal, mean 1,000 bytes, standard deviation 10 bytes (5th and 95th percentiles both 1.5 KiB)")


def test_the_seq_kinds_a_cache_and_a_lookup_are_described():
    """Contract 0.16: a timeline's caches, a `lookup`, and the `seq` expressions in words."""
    d = describe.Describer({"name": "t", "params": {}, "actors": {}}, {}, 1)
    s = {"cat": [{"prefix": [{"shared": {"id": 1, "n": 4}}, 2]}, {"fresh": 4}]}
    tl = {"timeline": {"name": "tl", "caches": [
        {"name": "disk", "order": [{"cached": "touched"}], "capacity": 64, "unit": "bytes"}, {"name": "all"}],
        "body": [{"store": {"cache": "disk", "keys": {"index": "j", "count": 2, "key": {"chunk_key": {"seq": s, "chunk": {"index": "j"}, "per": 4}}},
                            "present": "touch", "found": "h", "size": 2}}]}}
    lines = d.body([tl], 0)
    assert "Its caches: cache `disk`, evicting the entry used longest ago past 64 bytes; cache `all`, keeping every entry." in lines[0], lines
    assert lines[1] == ("  - Stores, of the 2 keys `chunk_key(cat(prefix(shared(1, 4), 2), fresh(4)), j, 4)`, `j` from `0`, in cache `disk`, "
                        "those it lacks, those held touched first, as one event; `h` is the leading ones held before it."), lines
    assert d.sym({"chunk_key": {"seq": {"ref": "s"}, "chunk": 0, "per": 4}}) == "chunk_key(s, 0, 4)"
    assert d.sym({"seq_len": {"ref": "s"}}) == "seq_len(s)"
    assert d.gist([tl]) == ""                       # a lookup alone does no I/O
    lru = {"timeline": {"name": "tl", "caches": [{"name": "d", "order": [{"cached": "touched"}], "capacity": 3}], "body": []}}
    assert "cache `d`, evicting the entry used longest ago past 3 entries." in d.body([lru], 0)[0]


def test_orders_holds_resources_and_now_are_described():
    """Contract 0.18: a cache's order and `full`, a held lookup, `acquire`, `release`, `now`, `cached`."""
    d = describe.Describer({"name": "t", "params": {}, "actors": {}}, {}, 1)
    tiers = [{"name": "hbm", "order": [{"cached": "freed"}, {"neg": {"cached": "pos"}}], "capacity": 8, "full": "wait"},
             {"name": "pin", "capacity": 4, "full": "fail"}]
    tl = {"timeline": {"name": "tl", "caches": tiers, "resources": [{"name": "slots", "capacity": 2}],
          "body": [{"acquire": {"resource": "slots", "n": 1, "hold": "s"}},
                   {"store": {"cache": "hbm", "keys": {"index": "j", "count": 4, "key": {"index": "j"}}, "present": "touch", "found": "h", "hold": "kv"}},
                   {"release": {"hold": "kv"}}, {"release": {"hold": "s"}}]}}
    lines = d.body([tl], 0)
    assert ("cache `hbm`, evicting past 8 entries the entry least by (cached.freed, −cached.pos); a store that finds no room "
            "waits for a release; cache `pin`, keeping every entry up to 4 entries; a store that finds no room fails.") in lines[0], lines
    assert "Its resource `slots` of 2 units." in lines[0]
    assert lines[1] == "  - Takes 1 units of `slots` as `s`, waiting in planned time while they are not free, first come first."
    assert "The lane holds them under `kv` until it releases it" in lines[2]
    assert lines[3:] == ["  - Releases `kv`.", "  - Releases `s`."]
    assert d.sym({"now": {}}) == "now"


def test_entries_in_groups_are_described():
    d = describe.Describer({"name": "t", "params": {}, "actors": {}}, {}, 1)
    assert d.sym({"published": {"timeline": "tl", "group": {"index": "s"}}}) == "published(tl, group s)"
    assert d.sym({"entry": {"timeline": "tl", "group": 2, "index": 0, "key": "v"}}) == "tl[0 of group 2].v"
    assert d.body([{"publish": {"timeline": "tl", "group": 2, "values": {"v": 1}}}], 0) == ["- Publishes to `tl`, group `2`: v = `1`."]


def test_timed_eviction_eviction_bodies_and_ranges_are_described():
    """Contract 0.19: a cache's `evict` and `on_evict`, `holds`, `touch`, `store`, `victim`; its
    fill, `used` and `entries` (contract 0.29), in a rule and on a lane."""
    d = describe.Describer({"name": "t", "params": {}, "actors": {}}, {}, 1)
    g3 = {"name": "g3", "order": [{"cached": "touched"}, {"neg": {"cached": "pos"}}], "capacity": 10,
          "evict": {"every": 1000, "when": {"ge": [{"used": "g3"}, 8]}, "count": 2},
          "on_evict": {"lanes": 4, "body": [{"unlink": {"file": {"file": {"dataset": "d", "id": {"victim": {}}}}}}]}}
    s = {"fresh": 4}
    key = {"chunk_key": {"seq": s, "chunk": {"index": "j"}, "per": 1}}
    tl = {"timeline": {"name": "tl", "caches": [g3], "body": [
        {"holds": {"cache": "g3", "keys": {"index": "j", "from": 0, "count": 4, "key": key}, "bind": "hs"}},
        {"let": {"name": "h", "value": {"run": {"array": "hs", "from": 0}}}},
        {"touch": {"cache": "g3", "keys": {"index": "j", "from": 0, "count": {"ref": "h"}, "key": key}}},
        {"store": {"cache": "g3", "keys": {"index": "j", "from": {"ref": "h"}, "count": 4, "key": key}}},
        {"store": {"cache": "g3", "keys": {"index": "j", "count": 1, "key": 7}}},
        {"let": {"name": "room", "value": {"sub": [10, {"used": "g3"}]}}}]}}
    lines = d.body([tl], 0)
    assert "when `g3.used ≥ 8`" in lines[0], lines
    assert "a store past it is dropped" in lines[0], lines
    assert "Each victim of cache `g3`, on 4 eviction lanes" in lines[1], lines
    assert any("`hs` is the indices, of the 4 keys `chunk_key(fresh(4), j, 1)`, `j` from `0`, whose keys cache `g3` holds now" in l and "nothing changed" in l for l in lines), lines
    assert any("run(hs from 0)" in l for l in lines), lines
    assert any(l.strip().startswith("- Touches those of the `h` keys `chunk_key(fresh(4), j, 1)`, `j` from `0`, that are held in cache `g3`") for l in lines), lines
    assert any("Stores, of the 1 keys `7`, `j` from `0`, in cache `g3`, those it lacks, as one event." in l for l in lines), lines
    assert any("g3.used" in l and "room" in l for l in lines[2:]), lines
    assert d.sym({"victim": {}}) == "victim" and d.sym({"entries": "g3"}) == "g3.entries" and d.sym({"used": "g2"}) == "g2.used"
    tl = {"timeline": {"name": "tl", "caches": [g3], "body": [
        {"store": {"cache": "g3", "keys": {"index": "j", "from": 0, "count": 4, "key": key}, "taken": "t2"}},
        {"store": {"cache": "g3", "keys": {"index": "j", "count": {"len": "t2"}, "key": {"elem": {"array": "t2", "index": {"index": "j"}}}},
                   "present": "touch", "taken": "t3"}}]}}
    lines = d.body([tl], 0)
    assert any("`t2` is the indices it stored" in l for l in lines), lines
    assert any("those held touched first" in l and "`t3` is the indices it stored" in l for l in lines), lines
    assert "tier" not in "".join(lines)


def test_workers_submit_and_span_are_described():
    """Contract 0.20: a timeline's `workers`, a `submit`'s body on a worker lane, a `span`."""
    d = describe.Describer({"name": "t", "params": {}, "actors": {}}, {}, 1)
    st = {"stat": {"file": {"file": {"dataset": "d", "id": 1}}}}
    tl = {"timeline": {"name": "tl", "workers": [{"name": "store", "lanes": 4, "staging": 2147483648}], "body": [
        {"group": {"name": "mg15", "measure": "load", "body": [st]}}, {"submit": {"workers": "store", "body": [st]}}]}}
    lines = d.body([tl], 0)
    assert "Its workers `store`: 4 worker lanes, staging" in lines[0], lines
    assert lines[1].strip() == "- Measured as `load`, a request's own time:", lines
    assert lines[3].strip() == "- On a worker lane of `store`, at this lane's planned time:", lines
    assert d.gist([{"submit": {"workers": "store", "body": [st]}}]).startswith("on a worker lane, "), d.gist([{"submit": {"workers": "store", "body": [st]}}])
    # contract 0.26: a submit its span waits for
    lines = d.body([{"timeline": {"name": "tl", "workers": [{"name": "store", "lanes": 4, "staging": 2147483648}], "body": [
        {"group": {"name": "mg16", "measure": "load", "body": [{"submit": {"workers": "store", "join": True, "body": [st]}}]}}]}}], 0)
    assert lines[2].strip() == "- On a worker lane of `store`, at this lane's planned time, the measured group waiting for it:", lines
    # contract 0.21: a span naming the staging its loads draw on
    lines = d.body([{"timeline": {"name": "tl", "workers": [{"name": "store", "lanes": 4, "staging": 2147483648}], "body": [
        {"group": {"name": "mg17", "measure": "load", "staging": "store", "body": [st]}}]}}], 0)
    assert lines[1].strip() == "- Measured as `load`, a request's own time, its reads drawing on the staging of `store`:", lines


def test_holds_and_sets_are_described():
    """Contract 0.28: what a cache holds of a key range, the sets made of it, and their measures."""
    d = describe.Describer({"name": "t", "params": {}, "actors": {}}, {}, 1)
    ks = {"index": "j", "count": 4, "key": {"index": "j"}}
    lines = d.body([{"timeline": {"name": "tl", "caches": [{"name": "g3", "capacity": 4}], "body": [
        {"holds": {"cache": "g3", "keys": ks, "bind": "s3"}},
        {"set": {"bind": "x", "op": "union", "of": ["s3", "s4"]}},
        {"set": {"bind": "y", "op": "intersect", "of": ["s3", "s4"]}},
        {"set": {"bind": "z", "op": "minus", "of": ["s4", "s3", "s2"]}},
        {"let": {"name": "h", "value": {"add": [{"run": {"array": "x", "from": 0}}, {"below": {"array": "z", "bound": 3}}]}}}]}}], 0)
    got = [l.strip() for l in lines[-5:]]
    assert got[0] == "- `s3` is the indices, of the 4 keys `j`, `j` from `0`, whose keys cache `g3` holds now, every one, ascending; nothing changed.", got
    assert got[1] == "- `x` is the indices any of `s3`, `s4` holds, ascending.", got
    assert got[2] == "- `y` is the indices all of `s3`, `s4` hold, ascending.", got
    assert got[3] == "- `z` is the indices of `s4` that none of `s3`, `s2` holds, ascending.", got
    assert "run(x from 0)" in got[4] and "below(z, 3)" in got[4], got


def test_a_span_outside_a_timeline_is_described_as_elapsed_time():
    """Contract 0.24: outside a timeline a span is the elapsed time of its body; in one, a request's wait."""
    d = describe.Describer({"name": "t", "params": {}, "actors": {}}, {}, 1)
    st = {"stat": {"file": {"file": {"dataset": "d", "id": 1}}}}
    sp = {"group": {"name": "mg18", "measure": "load", "body": [st]}}
    assert d.body([sp], 0)[0] == "- Measured as `load`, the elapsed time of what follows, each time it is entered:"
    lines = d.body([{"timeline": {"name": "tl", "body": [sp]}}], 0)
    assert any("Measured as `load`, a request's own time:" in l for l in lines), lines
    assert d.body([sp], 0)[0].endswith("each time it is entered:")           # and outside one again after


def test_a_timeline_of_run_order_says_so():
    """Contract 0.30: a timeline whose order follows the run is described as one; one of
    planned order reads as before."""
    d = describe.Describer({"name": "t", "params": {}, "actors": {}}, {}, 1)
    st = {"stat": {"file": {"file": {"dataset": "d", "id": 1}}}}
    plan = d.body([{"timeline": {"name": "tl", "body": [st]}}], 0)[0]
    assert plan.endswith("planned together and taken in planned order."), plan
    run = d.body([{"timeline": {"name": "tl", "order": "run", "body": [st]}}], 0)[0]
    assert "planned together and taken in the order of the run:" in run, run
    assert "a lane's clock after an op is the time the op completed" in run, run
    assert "A dry run with no log of a run takes them in planned order." in run, run


def test_a_demand_is_described():
    """Contract 0.30: a `demand` reads as what the lane states, whatever the run does."""
    d = describe.Describer({"name": "t", "params": {}, "actors": {}}, {}, 1)
    lines = d.body([{"timeline": {"name": "tl", "body": [{"demand": {"values": {"len": 7, "turn": {"index": "i"}}}}]}}], 0)
    assert lines[-1].strip() == "- States its demand, the same whatever the run does: len = `7`, turn = `i`.", lines


def test_a_recompute_and_a_window_are_described():
    """Contract 0.37: a `compute`'s two parts, and a timeline's judged window and history."""
    d = describe.Describer({"name": "t", "params": {}, "actors": {}}, {}, 1)
    lines = d.body([{"timeline": {"name": "tl", "window": {"history": 100, "warmup": 5, "measured": 10},
                                  "body": [{"compute": {"ns": 10, "recompute": {"demand_now": {}}}}]}}], 0)
    assert "Its judged window: a measured group counts when its demand-clock start lies from" in lines[0], lines
    assert "before time zero; an op planned before zero is never issued." in lines[0], lines
    assert "recomputing what storage did not give (on the planned clock, not the demand clock)" in lines[-1], lines
    assert "demand_now" in lines[-1], lines


def test_a_state_namespace_is_described_as_one():
    """Contract 0.38 (brief item 59): a `state` namespace is made by datagen and changed by the run,
    not empty at the start."""
    d = describe.Describer({"name": "t", "params": {}, "actors": {}}, {}, 1)
    out = d.namespace("kv", {"pattern": "kv/{k}", "fields": {"k": "int"}, "size": "as_written", "seed": 7, "state": True})
    assert "objects a state, made before the run by `aeiou datagen`" in out[0] and "empty at the start" not in out[0], out


def test_a_keyed_group_and_a_count_are_described():
    """Contract 0.39: a measured group whose instances of one key are one (a turn), and a count of
    what the run did; a count says nothing in a gist."""
    d = describe.Describer({"name": "t", "params": {}, "actors": {}}, {}, 1)
    st = {"stat": {"file": {"file": {"dataset": "d", "id": 1}}}}
    lines = d.body([{"timeline": {"name": "tl", "body": [
        {"group": {"name": "tg", "measure": "turn", "key": {"index": "i"}, "close": {"ref": "last"}, "body": [st]}},
        {"count": {"name": "skipped", "n": 1}}]}}], 0)
    assert lines[1].strip() == ("- Measured as `turn`, one instance for every `i` on this lane, from the first to the end of the one "
                                "where `last` holds, with what stands between them:"), lines
    assert lines[-1].strip() == "- Counts `1` toward `skipped`, what the run did, reported after it.", lines
    assert d.gist([{"count": {"name": "skipped", "n": 1}}]) == "", d.gist([{"count": {"name": "skipped", "n": 1}}])


def test_hooks_emits_and_the_clock_are_described():
    """Contract 0.41: a hook by its scope, an emit by its reduction, `clock` and `word` by name."""
    d = describe.Describer({"name": "t", "params": {}, "actors": {}}, {}, 1)
    b = [{"hook": {"name": "sync", "scope": "host"}},
         {"emit": {"name": "x", "value": {"sub": [{"clock": {}}, {"ref": "t0"}]}, "reduce": "hist"}},
         {"hook": {"name": "drop_caches", "scope": "run"}}, {"hook": {"name": "sync", "scope": "instance"}}]
    assert d.body(b, 0) == ["- A sync, once a host, or the command the run binds to `sync`.",
                            "- Reports `clock − t0` as `result.emit.x`, reduced by `hist` over every instance and host.",
                            "- A drop of the client's caches, once for the run, or the command the run binds to `drop_caches`.",
                            "- A sync, or the command the run binds to `sync`."]
    assert d.gist(b) == "a sync, once a host; a drop of the client's caches, once for the run; a sync"
    assert d.sym({"word": {}}) == "word"


def test_integer_division_is_worked_out_as_the_runner_works_it_out():
    """`div` the floor, `ceil_div` the ceiling, and `mod` Euclid's, never negative, whatever the
    signs (RC2 review: `mod` by a negative divisor was Python's, 7 mod -2 printed as -1)."""
    d = describe.Describer({"name": "t", "params": {}, "actors": {}}, {}, 1)
    for x, y, floor, ceil, mod in ((7, 2, 3, 4, 1), (7, -2, -4, -3, 1), (-7, 2, -4, -3, 1), (-7, -2, 3, 4, 1), (8, -2, -4, -4, 0)):
        assert [d.const({k: [x, y]}) for k in ("div", "ceil_div", "mod")] == [floor, ceil, mod], (x, y)


def D(**ast):
    return describe.Describer({"name": "t", "params": {}, "actors": {}, **ast}, {}, 1)


STAT = {"stat": {"file": {"ref": "f"}}}


def test_an_fadvise_s_range_is_described():
    """An absent `len` is the kernel's 0, to the end of the file (it was a KeyError)."""
    said = lambda **a: D().op("fadvise", {"file": {"ref": "f"}, "advice": "WILLNEED", **a})
    assert said() == "`posix_fadvise` `f` `WILLNEED`"
    assert said(offset=4096) == said(offset=4096, len=0) == "`posix_fadvise` `f` `WILLNEED`, to the end from 4 KiB"
    assert said(len=8192) == "`posix_fadvise` `f` `WILLNEED`, 8 KiB from 0 bytes"
    assert said(offset=4096, len=8192) == "`posix_fadvise` `f` `WILLNEED`, 8 KiB from 4 KiB"


def test_an_actor_s_count_is_described():
    """One a replica, one a GPU, a number, or a count only a run knows, `hosts` (it was a TypeError)."""
    def said(count, replicas=2):
        actor = {"body": [STAT], **({} if count is None else {"count": count})}
        d = describe.Describer({"name": "t", "params": {"tp": {"default": 4}}, "actors": {"a": actor}}, {}, replicas)
        return d.paragraph([]).split(". ", 1)[1], next(l for l in d.account() if l.startswith("### The"))
    assert said(None) == ("Each of the 2 `a` actors (one per replica): stat.", "### The `a` actor (2 instances, one per replica)")
    assert said({"param": "gpus"}) == ("Each of the 8 `a` actors (one per GPU): stat.", "### The `a` actor (8 instances, one per GPU)")
    assert said(None, 1) == ("The one `a` actor (one per replica): stat.", "### The `a` actor (1 instance, one per replica)")
    assert said(3) == ("Each of the 3 `a` actors: stat.", "### The `a` actor (3 instances)")
    assert said({"param": "hosts"}) == ("Each of the `hosts` `a` actors: stat.", "### The `a` actor (`hosts` instances)")
    assert said({"mul": [2, {"param": "hosts"}]})[0] == "Each of the `2 × hosts` `a` actors: stat."


def test_a_loop_of_no_iterations_is_described_as_one():
    """It read "0 times, `i` = 0 to -1"."""
    d = describe.Describer({"name": "t", "params": {"n": {"default": 0}}, "actors": {}}, {}, 1)
    for to, src in ((0, ""), (-1, ""), ({"param": "n"}, " (`n`)")):
        loop = {"loop": {"index": "i", "to": to, "body": [STAT]}}
        assert d.body([loop]) == [f"- 0 times{src}, so nothing of this here:", "  - `stat` `f`."]
        assert d.gist([loop]) == ""
    assert d.gist([{"loop": {"index": "i", "from": 5, "to": 5, "body": [STAT]}}]) == ""
    assert d.gist([{"parallel": {"index": "i", "width": 0, "body": [STAT]}}]) == ""


def test_a_loop_s_start_and_step_are_in_the_paragraph_and_the_account():
    """The paragraph dropped both: every rank of IO500's find was said to walk every tree."""
    d = D(datasets={"d": {"pattern": "d/{id div 10}/{id}", "layout": "whole", "access": "map", "count": 100, "size": 1, "seed": 1}})

    def said(**a):
        loop = [{"loop": {"index": "i", "body": [STAT], **a}}]
        return d.gist(loop), d.body(loop)[0]
    assert said(to=10) == ("10 times: stat", "- 10 times, `i` = 0 to 9:")
    assert said(to=10, **{"from": 0}) == ("10 times: stat", "- 10 times, `i` = 0 to 9:")
    assert said(to=1)[0] == "once: stat"
    assert said(to=10, **{"from": 2}) == ("for each `i` from 2 below 10: stat", "- For `i` from 2 while below 10:")
    assert said(to=10, step=3) == ("for each `i` from 0 below 10 in steps of 3: stat", "- For `i` from 0 while below 10, in steps of 3:")
    assert said(to=10, step=4, **{"from": {"actor": "id"}}) == ("for each `i` from `actor id` below 10 in steps of 4: stat",
                                                               "- For `i` from `actor id` while below 10, in steps of 4:")
    assert said(to={"param": "hosts"}) == ("for each `i` below `hosts`: stat", "- For `i` from 0 while below `hosts`:")
    # a dataset's directories, all of them or from one on
    assert said(to={"dirs": "d"}) == ("for each of the 10 directories of `d`: stat", "- For each of the 10 directories `i` of `d`:")
    assert said(to={"dirs": "d"}, **{"from": 3}) == ("for each `i` from 3 below 10: stat", "- For `i` from 3 while below 10 (`dirs(d)`):")


def test_a_namespace_s_content_is_described():
    """Contract 0.41's words, not the seed's bytes, which such a namespace never writes."""
    n = {"pattern": "o/{k}", "fields": {"k": "int"}, "size": 4096, "seed": 0x10500e}
    assert D().namespace("o", n)[1] == "Content seed `0x10500e`."
    word = {"add": [{"mul": [{"field": "k"}, 256]}, {"word": {}}]}
    assert D().namespace("o", {**n, "content": {"word": word}, "doc": "IOR's."})[1] == (
        "Every write carries words from its first byte, whatever its offset: the 8-byte little-endian word at "
        "index `word` is `the object's k × 256 + word`, and each byte of a tail under 8 bytes is the low byte of its index in the write; "
        "the content seed `0x10500e` is not used. IOR's.")


def test_every_op_is_said_as_it_is_issued():
    """Each op's sentence in the account and its words in the paragraph, whole."""
    d = describe.Describer({"name": "t", "params": {"n": {"default": 8, "unit": "bytes"}}, "actors": {}}, {}, 1)
    f = {"file": {"ref": "f"}}
    for k, a, account, gist in (
            ("open", {"flags": ["RDONLY"]}, "`open` `f` (RDONLY)", "open"),
            ("open", {"flags": ["RDONLY", "DIRECT"]}, "`open` `f` (RDONLY|DIRECT)", "open with O_DIRECT"),
            ("open", {"flags": ["WRONLY", "CREAT", "DIRECT"], "mode": 0o644, "expect": ["EEXIST", "ENOENT"]},
             "`open` `f` (WRONLY|CREAT|DIRECT, mode 0o644) (may fail with EEXIST, ENOENT)", "open for writing with O_DIRECT"),
            ("open", {"flags": ["RDWR"]}, "`open` `f` (RDWR)", "open for writing"),
            ("read", {"len": 4096}, "`read` `f`: 4 KiB at the file position", "read 4 KiB"),
            ("read", {"len": 4096, "offset": 512}, "`read` `f`: 4 KiB at offset 512 bytes", "read 4 KiB at an offset"),
            ("read", {"len": 4096, "repeat": "until_eof"},
             "`read` `f`: requests of 4 KiB at the file position until end of file, the short or empty last one included", "read in 4 KiB requests to end of file"),
            ("write", {"len": {"param": "n"}, "offset": 0, "repeat": 3},
             "`write` `f`: 3 requests of 8 bytes (`n`) at offset 0 bytes", "3 writes of 8 bytes at an offset"),
            ("lseek", {"offset": 0, "whence": "END"}, "`lseek` `f` to 0 from the end", "lseek"),
            ("lseek", {"offset": 4096, "whence": "SET"}, "`lseek` `f` to 4 KiB from the start", "lseek"),
            ("lseek", {"offset": 1, "whence": "CUR"}, "`lseek` `f` to 1 byte from the current position", "lseek"),
            ("ioctl", {"request": "FIONREAD", "expect": ["ENOTTY"]}, "`ioctl` `f` `FIONREAD` (may fail with ENOTTY)", "ioctl FIONREAD"),
            ("fadvise", {"advice": "DONTNEED"}, "`posix_fadvise` `f` `DONTNEED`", "fadvise DONTNEED"),
            ("ftruncate", {"len": 1024}, "`ftruncate` `f` to 1 KiB", "ftruncate"),
            ("truncate", {"len": 0}, "`truncate` `f` to 0 bytes", "truncate"),
            ("fallocate", {"len": 4096}, "`fallocate` `f`: 4 KiB from 0 bytes", "fallocate"),
            ("fallocate", {"len": 4096, "offset": 8192, "mode": ["PUNCH_HOLE", "KEEP_SIZE"]},
             "`fallocate` `PUNCH_HOLE|KEEP_SIZE` `f`: 4 KiB from 8 KiB", "fallocate"),
            ("access", {"mode": ["R_OK", "W_OK"]}, "`access` `f` `R_OK|W_OK`", "access"),
            ("unlink", {"expect": ["ENOENT"]}, "`unlink` `f` (may fail with ENOENT)", "unlink"),
            ("close", {}, "`close` `f`", "close")):
        assert d.body([{k: {**f, **a}}]) == [f"- {account}."]
        assert d.gist([{k: {**f, **a}}]) == gist
    for k, a, account, gist in (("readdir", {"dir": {"ref": "h"}, "repeat": "until_end"}, "`readdir` `h` to the end", "readdir to the end"),
                                ("mkdir", {"dir": {"ref": "h"}, "expect": ["EEXIST"]}, "`mkdir` `h` (may fail with EEXIST)", "mkdir"),
                                ("rename", {"from": {"ref": "f"}, "to": {"ref": "g"}}, "`rename` `f` to `g`", "rename")):
        assert d.body([{k: a}]) == [f"- {account}."]
        assert d.gist([{k: a}]) == gist
    # equal ops in a row are counted, others listed
    stat, close = {"stat": f}, {"close": f}
    assert d.gist([stat]) == "stat" and d.gist([stat, stat, close, stat, stat, stat]) == "stat twice, close, stat 3 times"


def test_what_a_binding_holds_is_described():
    d = D(datasets={"m": {"access": "map"}, "s": {"access": "stream"}})
    ref = {"ref": "x"}
    for h, account, gist in (
            ({"consume": "m"}, "the next sample of `m` from the shuffle, without replacement", "the next sample of `m`"),
            ({"consume": "s"}, "the next shard (a whole file) of `s` from the shuffle, without replacement", "the next shard of `s`"),
            ({"pick": {"dataset": "m"}}, "a sample of `m` drawn with replacement, uniform over the ids", "a sample of `m` drawn with replacement"),
            ({"pick": {"dataset": "m", "dist": {"zipf": {"s": 1.1}}}},
             "a sample of `m` drawn with replacement, Zipf over the ids of `m` with exponent 1.1, in a rank order fixed by the dataset seed",
             "a sample of `m` drawn with replacement"),
            ({"file": {"dataset": "m", "id": 3}}, "file 3 of `m`", "a file of `m`"),
            ({"file": {"dataset": "m", "id": 3, "chunk": 2}}, "chunk object 2 of file 3 of `m`", "a file of `m`"),
            ({"file": {"of": ref}}, "the file holding `x`", "the file holding it"),
            ({"dir": {"dataset": "m", "id": 3}}, "directory 3 of `m`", "a directory of `m`"),
            ({"object": {"namespace": "o", "fields": {"k": 1, "j": {"index": "i"}}}}, "the object of `o` named by k = 1, j = `i`", "an object of `o`"),
            ({"inventory": "m"}, "the inventory of `m`", "the inventory of `m`"),
            ({"unit": {"of": ref}}, "the unit holding `x`", "a unit of it"),
            ({"unit": {"of": ref, "index": 4}}, "unit 4 of `x`", "a unit of it"),
            ({"unit": {"of": {"consume": "s"}}}, "the unit holding the next shard (a whole file) of `s` from the shuffle, without replacement",
             "a unit of the next shard of `s`"),
            ({"column": {"of": ref, "index": 1}}, "column chunk 1 of `x`", "a column chunk")):
        assert d.body([{"let": {"name": "v", "value": h}}]) == [f"- `v` is {account}."]
        assert d.gist([{"let": {"name": "v", "value": h}}, {"stat": {"file": {"ref": "v"}}}]) == f"on {gist}, stat"
    # a handle made of the one bound just before it is of that one; past an op, of "it"
    lets = [{"let": {"name": "v", "value": {"consume": "m"}}}, {"let": {"name": "w", "value": {"file": {"of": {"ref": "v"}}}}}]
    assert d.gist(lets + [{"stat": {"file": {"ref": "w"}}}]) == "on the file holding the next sample of `m`, stat"


def test_a_dataset_is_described():
    def said(**a):
        base = {"pattern": "d/{id div 10}/{id}", "layout": "whole", "access": "map", "count": 100, "size": {"const": 4096}, "seed": 255}
        return " ".join(D().dataset("d", {**base, **a}))
    assert said() == (
        "**`d`**, a dataset (`whole`, `map`): 100 samples, one sample a file; consumed as samples, drawn without replacement from a "
        "keyed shuffle and split over the GPUs by position (`g + G·(b·B + j)`). Named `d/{id div 10}/{id}`. Sample sizes: always 4 KiB. "
        "Dataset seed `0xff`.")
    assert "a dataset on an S3 store (" in said(protocol="s3") and said(doc="Of ours.").endswith("Dataset seed `0xff`. Of ours.")
    assert "each sample stored as chunk objects of 1 MiB (`{k}` in the name); looked up by id, never consumed." in said(layout="chunked", chunk=1 << 20, access="indexed")
    assert "20 samples a file; consumed as whole files (shards), drawn without replacement from a keyed shuffle and split over the GPUs by position, each read in order." \
        in said(layout="compound", samples_per_file=20, access="stream")
    assert "100 samples, one file of 100 slots of 4 KiB each; looked up" in said(layout="array", slot=4096, access="indexed")
    assert "An inventory, `list.txt` in the dataset's root, 8 bytes a sample." in said(inventory={"name": "list.txt", "entry": 8})
    assert "Written as format class `npz`, version `2`." in said(format={"class": "npz", "version": 2})
    assert "Written as format class `parquet`, reader `pyarrow`, framing: one column, 5 samples a unit." in \
        said(format={"class": "parquet", "reader": "pyarrow", "framing": {"unit": 5}})
    assert "framing: 2 columns." in said(format={"class": "x", "framing": {"columns": [{"weight": 1}, {"weight": 2}]}})
    # a divisor named by a parameter, and what datagen writes when a dry run said
    d = describe.Describer({"name": "t", "params": {"w": {"default": 10}}, "actors": {}, "datasets": {"d": {
        "pattern": "d/{id div w}/{id}", "layout": "whole", "access": "map", "count": 100, "size": {"const": 4096}, "seed": 1}}}, {}, 1)
    assert "Named `d/{id div w}/{id}` (`w` = 10)." in d.dataset("d", d.datasets["d"]) and d.dirs("d") == 10
    d.projection = {"d": {"files": 100, "directories": 1, "bytes": 1 << 20, "mean_file": 10486, "inventory_bytes": 0}}
    assert "At these parameters `aeiou datagen` writes 100 files in 1 directory, 1 MiB in all (a mean file of 10.2 KiB)." in d.dataset("d", d.datasets["d"])
    d.projection["d"].update(directories=11, inventory_bytes=2048)
    assert "writes 100 files in 11 directories, 1 MiB in all, the inventory's 2 KiB included (a mean" in " ".join(d.dataset("d", d.datasets["d"]))
    assert d.dirs("d") == 11


def test_a_dataset_s_directories_are_counted_from_its_pattern():
    def dirs(pattern, **a):
        return D(datasets={"d": {"pattern": pattern, "layout": "whole", "count": 95, **a}}).dirs("d")
    assert [dirs(p) for p in ("{id}", "d/{id}", "d/{id div 10}/{id}", "d/{id mod 7}/{id}", "d/{id mod 100}/{id}", "d/{id}/x")] == [0, 1, 10, 7, 95, 95]
    assert dirs("d/{id div 10}/{id}", layout="compound", samples_per_file=3) == 4        # of its 32 files
    assert dirs("d/{id div 50}/{id div 10}/{id}") is None                               # two levels: not one formula (it said 2)


def test_a_namespace_s_role_is_described():
    n = {"pattern": "o/{k}/{j}", "fields": {"k": "int", "j": "str"}, "size": "as_written", "seed": 7}
    said = lambda **a: D().namespace("o", {**n, **a})[0]
    assert said() == ("**`o`**, a namespace: objects written by this workload, empty at the start. Named `o/{k}/{j}` by `k`, `j`; "
                      "an object's size is the size the writes that create it leave.")
    assert "objects read, written by an earlier run." in said(input=True)
    assert "objects read, written by an earlier run of the same seed, GPUs, and common parameters (`same_run`)." in said(input=True, same_run=True)
    assert "a namespace on an S3 store: " in said(protocol="s3") and said(size=4096).endswith("an object's size is 4 KiB.")


def test_the_statements_that_move_batches_are_described():
    d = D()
    body = [{"channel": {"name": "c", "capacity": 4}}, {"channel": {"name": "u", "capacity": 1, "ordered": False}},
            {"put": {"channel": "c", "seq": 5}}, {"take": {"channel": "c"}},
            {"loader": {"name": "l", "index": "b", "workers": 2, "prefetch": 3, "batches": 10, "body": [STAT]}}, {"take": {"channel": "l"}},
            {"loader": {"name": "m", "index": "b", "workers": 1, "prefetch": 1, "batches": 1, "ordered": False, "body": []}}]
    assert d.body(body) == [
        "- A channel `c` of 4 slots, delivering in sequence order.", "- A channel `u` of 1 slots, delivering as items arrive.",
        "- Puts item 5 on `c`, waiting while it is full.", "- Takes the next item from `c`.",
        "- A loader `l`: 2 workers, worker w building batches w, w + W, …, each up to 3 batches ahead; 10 batches in all, delivered in "
        "batch order. For batch `b`:", "  - `stat` `f`.", "- Takes the next batch from the loader `l`.",
        "- A loader `m`: 1 workers, worker w building batches w, w + W, …, each up to 1 batches ahead; 1 batches in all, delivered as they "
        "are ready. For batch `b`:"]
    assert d.gist(body[2:6]) == ("put an item on `c`; take an item from `c`; 2 loader workers build 10 batches, up to 3 ahead each; per batch, "
                                 "stat; take a batch from `l`")


def test_the_statements_that_order_and_wait_are_described():
    d = describe.Describer({"name": "t", "params": {"n": {"default": 2000, "unit": "ns"}}, "actors": {}}, {}, 1)
    lanes = {"index": "w", "width": 4, "body": [STAT]}
    for node, account, gist in (
            ({"parallel": lanes}, ["- 4 in parallel, `w` = 0 onward, joined at the end:", "  - `stat` `f`."], "4 in parallel, each: stat"),
            ({"parallel": {**lanes, "from": 2, "step": 3, "join": False}},
             ["- 4 in parallel, `w` = `2` onward by `3`, not joined: the lane goes on at once:", "  - `stat` `f`."], "4 in parallel, each: stat"),
            ({"parallel": {**lanes, "width": 1}}, ["- 1 in parallel, `w` = 0 onward, joined at the end:", "  - `stat` `f`."], "stat"),
            ({"barrier": {"scope": "global"}}, ["- Waits at a barrier with every actor on every host."], "a barrier with every GPU"),
            ({"barrier": {"scope": "host"}}, ["- Waits at a barrier with every actor on its host."], "a barrier with its host's GPUs"),
            ({"barrier": {"scope": "pair"}}, ["- Waits at the barrier `pair`."], "barrier `pair`"),
            ({"compute": {"ns": {"param": "n"}}}, ["- Computes for 2 µs (`n`), no I/O."], "compute for 2 µs"),
            ({"compute": {"ns": 0}}, ["- Computes for 0 ns, no I/O."], ""),
            ({"phase": {"name": "p", "body": [STAT]}}, ["- Phase `p`:", "  - `stat` `f`."], "in phase `p`, stat"),
            ({"phase": {"name": "p", "body": []}}, ["- Phase `p`:"], ""),
            ({"group": {"name": "g", "body": [STAT]}}, ["- `stat` `f`."], "stat"),
            ({"trace": {"file": "a.trace", "sha256": "ab" * 32}},
             ["- Replays the captured trace `a.trace` literally (SHA-256 `abababababab…`), one lane per traced task."], "replay a captured trace"),
            ({"array": {"name": "a", "count": 3, "index": "i", "value": {"index": "i"}}}, ["- An array `a` of 3 values, each `i` at its `i`."], "")):
        assert (d.body([node]), d.gist([node])) == (account, gist)


def test_a_phase_named_by_a_condition_is_described():
    d = describe.Describer({"name": "t", "params": {"n": {"default": 1}}, "actors": {}}, {}, 1)
    name = lambda c: {"cond": {"if": c, "then": "warmup", "else": "run"}}
    assert d.label(name({"lt": [{"index": "i"}, 2]})) == "`warmup` while `i < 2`, else `run`,"
    assert (d.label(name({"lt": [{"param": "n"}, 2]})), d.label(name({"lt": [{"param": "n"}, 1]}))) == ("`warmup`", "`run`")


def test_amounts_are_in_their_units():
    a = describe.amount
    assert [a(v, "bytes") for v in (0, 1, 1023, 1024, 1536, 1 << 20, 5 << 40, 1 << 50, 1 << 60)] == \
        ["0 bytes", "1 byte", "1,023 bytes", "1 KiB", "1.5 KiB", "1 MiB", "5 TiB", "1 PiB", "1024 PiB"]
    assert [a(v, "ns") for v in (999, 1000, 1500000, 10**9, 90 * 10**9)] == ["999 ns", "1 µs", "1.5 ms", "1 s", "90 s"]
    assert [a(v, "tokens") for v in (1, 2)] == ["1 token", "2 tokens"]
    assert [a(v, None) for v in (None, True, False, "x", 1234567, 0.12345, 1234.6, 2.0)] == \
        ["none", "true", "false", "`x`", "1,234,567", "0.123", "1,235", "2"]


def test_formulas_keep_their_meaning_without_the_tree():
    """Brackets where, without them, the formula would read as another."""
    s = D().sym
    a, b, c = ({"param": x} for x in "abc")
    assert s({"sub": [a, {"sub": [b, c]}]}) == "a − (b − c)" and s({"sub": [{"sub": [a, b]}, c]}) == "a − b − c"
    assert s({"mul": [{"add": [a, b]}, c]}) == "(a + b) × c" and s({"add": [{"mul": [a, b]}, c]}) == "a × b + c"
    assert s({"and": [{"or": [a, b]}, {"not": c}]}) == "(a or b) and not c" and s({"or": [{"and": [a, b]}, c]}) == "a and b or c"
    assert s({"not": {"or": [a, b]}}) == "not (a or b)" and s({"neg": {"add": [a, b]}}) == "−(a + b)"
    assert s({"eq": [{"mod": [a, b]}, 0]}) == "(a mod b) = 0" and s({"mod": [a, b]}) == "a mod b"
    assert s({"cond": {"if": a, "then": b, "else": 0}}) == "(if a then b else 0)" and s({"min": [a, {"max": [b, c]}]}) == "min(a, max(b, c))"


def test_the_paragraph_gives_the_data_and_the_measured_shape():
    ast = {"name": "t", "doc": "What it is", "params": {}, "datasets": {
        "d": {"pattern": "d/{id}", "layout": "whole", "access": "map", "count": 1, "size": {"const": 4096}, "seed": 1},
        "e": {"pattern": "e/{id}", "layout": "compound", "samples_per_file": 5, "access": "stream", "count": 10, "size": {"const": 1}, "seed": 1}},
        "namespaces": {"o": {"size": "as_written"}, "i": {"size": 1024, "input": True}}, "actors": {}}
    shape = {"datasets": [{"name": "d", "bytes": 4096, "files": 1, "directories": 1}, {"name": "e", "bytes": 10, "files": 2, "directories": 3}],
             "replicas": 2, "seeds": [1, 2], "stable": False, "moving": ["skew"], "ops": 1005, "counts": {"stat": 5, "read": 1000},
             "bytes_read": 4096, "bytes_written": 0, "attributes": {
                 "read_share": {"class": "read-only", "value": 1.0}, "skew": {"class": None, "value": None},
                 "reads_own_writes": {"class": "no", "value": False}, "run_length_read": {"class": "short", "value": 4096},
                 "metadata": {"class": "light", "value": 0.005}}}
    d = describe.Describer(ast, {}, 2, shape=shape)
    assert d.paragraph(["In the catalog", ""]) == (
        "What it is. In the catalog. `d` holds 1 sample, one a file (4 KiB in 1 file), consumed in a keyed shuffle without replacement; sizes always 4 KiB. "
        "`e` holds 10 samples, 5 a file (10 bytes in 2 files and 3 directories), consumed shard by shard in a keyed shuffle; sizes always 1 byte. "
        "It writes the objects of `o`, each as written. It reads the objects of `i`, each 1 KiB. "
        "Measured by dry run at 2 replicas (1,005 ops: 1,000 read, 5 stat; 4 KiB read, nothing written): share of bytes read: read-only (100%); "
        "reads its own writes: no; read runs: short (4 KiB); metadata ops per data op: light (0.005).")
    assert d.shape_table() == [
        "### Measured shape", "", "From `aeiou dry-run --metrics-json` at 2 replicas, the median of seeds 1, 2; the seeds differ on skew.", "",
        "Ops in all (seed 1): 1,005: 1,000 `read`, 5 `stat`; 4 KiB read, nothing written.", "", "| Attribute | Class | Value |", "|---|---|---|",
        "| `read_share` (share of bytes read) | read-only | 100% |", "| `skew` (share of accessed bytes on the most accessed 1% of bytes) | — | — |",
        "| `reads_own_writes` (reads its own writes) | no | no |", "| `run_length_read` (read runs) | short | 4 KiB |",
        "| `metadata` (metadata ops per data op) | light | 0.005 |", ""]


def test_the_parameters_and_the_api_are_described():
    ast = {"name": "t", "params": {"n": {"default": 8, "unit": "bytes", "doc": "a | b"}, "arr": {"default": list(range(9))}, "two": {"default": [1, 2]}}, "actors": {}}
    d = describe.Describer(ast, {"n": 1024}, 1)
    assert d.parameters()[2:] == ["| `n` | 1 KiB | 8 bytes | bytes | a \\| b |", "| `arr` | [0, 1, 2, 3, 4, 5, 6, 7, …] (9 values) | same | — |  |",
                                  "| `two` | [1, 2] | same | — |  |"]
    api = lambda **a: next(l for l in D(**a).account() if l.startswith("The API"))
    assert api().startswith("The API the traced application used: `posix` sync (none declared); a run under another")
    assert api(posix="io_uring", cache="direct", s3="async").startswith("The API the traced application used: `posix` io_uring, `cache` direct, `s3` async; ")
    assert D().parameters() == ["None."]


def test_a_condition_and_its_branches_are_described():
    d = describe.Describer({"name": "t", "params": {"n": {"default": 3}}, "actors": {}}, {}, 1)
    fsync = {"fsync": {"file": {"ref": "f"}}}

    def said(c, **a):
        node = [{"cond": {"if": c, "then": [STAT], **a}}]
        return d.gist(node), d.body(node)
    yes, no, open_ = {"gt": [{"param": "n"}, 2]}, {"gt": [{"param": "n"}, 5]}, {"eq": [{"actor": "id"}, 0]}
    assert said(yes, **{"else": [fsync]}) == ("stat", ["- If `n > 2` (true here):", "  - `stat` `f`.", "- Otherwise (not taken here):", "  - `fsync` `f`."])
    assert said(no, **{"else": [fsync]}) == ("fsync", ["- If `n > 5` (false here: skipped):", "  - `stat` `f`.", "- Otherwise (taken here):", "  - `fsync` `f`."])
    assert said(no)[0] == ""
    assert said(open_, **{"else": [fsync]}) == ("when `actor id = 0`, stat, otherwise fsync",
                                                ["- If `actor id = 0`:", "  - `stat` `f`.", "- Otherwise:", "  - `fsync` `f`."])
    assert said(open_) == ("when `actor id = 0`, stat", ["- If `actor id = 0`:", "  - `stat` `f`."])


def test_an_expression_of_parameters_and_literals_is_worked_out():
    """To the runner's value; one that depends on anything else is left a formula."""
    values = {"n": 6, "b": True, "xs": [3, 4, 5], "none": None}
    d = describe.Describer({"name": "t", "params": {}, "actors": {}, "datasets": {"d": {"count": {"param": "n"}}, "o": {"count": {"param": "hosts"}}}}, values, 1)
    i, n = {"index": "i"}, {"param": "n"}
    for e, value in ((n, 6), ({"count": "d"}, 6), ({"len": "xs"}, 3), ({"sum": "xs"}, 12), ({"elem": {"array": "xs", "index": 0}}, 3),
                     ({"elem": {"array": "xs", "index": 2}}, 5), ({"add": [n, 2]}, 8), ({"sub": [n, 2]}, 4), ({"mul": [n, 2]}, 12), ({"min": [n, 2]}, 2),
                     ({"max": [n, 2]}, 6), ({"neg": n}, -6), ({"div": [n, 0]}, 0), ({"mod": [n, 0]}, 0), ({"ceil_div": [n, 0]}, 0), ({"div": [n, 1]}, 6),
                     ({"mod": [i, 1]}, 0), ({"cond": {"if": {"param": "b"}, "then": 1, "else": 2}}, 1), ({"cond": {"if": {"not": {"param": "b"}}, "then": 1, "else": 2}}, 2),
                     ({"eq": [n, 6]}, True), ({"ne": [n, 6]}, False), ({"lt": [n, 6]}, False), ({"le": [n, 6]}, True), ({"gt": [n, 6]}, False), ({"ge": [n, 6]}, True),
                     ({"lt": [n, 7]}, True), ({"le": [n, 5]}, False), ({"gt": [n, 5]}, True), ({"ge": [n, 7]}, False),
                     ({"and": [{"eq": [n, 6]}, {"eq": [n, 5]}]}, False), ({"and": [{"eq": [n, 6]}, {"lt": [n, 9]}]}, True),
                     ({"or": [{"eq": [n, 6]}, {"eq": [n, 5]}]}, True), ({"or": [{"eq": [n, 4]}, {"eq": [n, 5]}]}, False),
                     ({"and": [{"eq": [i, 6]}, {"eq": [n, 5]}]}, False), ({"or": [{"eq": [i, 6]}, {"eq": [n, 6]}]}, True)):     # whatever `i` is
        got = d.fold(e)
        assert isinstance(got, describe.K) and got.value == value and type(got.value) is type(value), e
    for e in (i, {"add": [i, 1]}, {"mod": [i, 2]}, {"mod": [n, i]}, {"not": i}, {"neg": i}, {"count": "o"}, {"elem": {"array": "xs", "index": 3}}, {"elem": {"array": "xs", "index": -1}},
              {"elem": {"array": "xs", "index": i}}, {"len": "bound"}, {"actor": "count"}, {"actor": "id"}, {"cond": {"if": i, "then": 1, "else": 1}},
              {"and": [{"eq": [i, 6]}, {"eq": [n, 6]}]}, {"or": [{"eq": [i, 6]}, {"eq": [n, 5]}]}):
        assert d.fold(e) is e and d.const(e) is None, e
    # a value the case has not given orders with nothing
    assert [d.const({k: [{"param": "none"}, 1]}) for k in ("eq", "ne", "lt", "le", "gt", "ge", "add")] == [False, True, False, False, False, False, None]
    assert [d.const({k: [1, {"param": "none"}]}) for k in ("eq", "ne", "lt", "le", "gt", "ge", "add")] == [False, True, False, False, False, False, None]


def test_a_value_is_in_the_unit_of_what_it_is_made_of():
    params = {"by": {"default": 4096, "unit": "bytes"}, "t": {"default": 4096, "unit": "ns"}, "n": {"default": 4096, "unit": "count"},
              "u": {"default": 4096, "unit": "none"}, "sz": {"default": [4096], "unit": "bytes"}}
    d = describe.Describer({"name": "t", "params": params, "actors": {}}, {}, 1)
    by, t, n, u = ({"param": p} for p in ("by", "t", "n", "u"))
    d.let({"name": "r", "value": by})
    d.let({"name": "drawn", "value": {"draw": by}})
    for e, unit in ((by, "bytes"), (t, "ns"), (u, None), (4096, None), ({"elem": {"array": "sz", "index": 0}}, "bytes"), ({"sum": "sz"}, "bytes"), ({"len": "sz"}, "count"),
                    ({"ref": "r"}, "bytes"), ({"at": {"ref": "r", "index": 0}}, "bytes"), ({"prev": {"ref": "r", "init": 0}}, "bytes"), ({"ref": "drawn"}, "bytes"),
                    ({"size": {"ref": "f"}}, "bytes"), ({"offset": {"ref": "f"}}, "bytes"), ({"units": {"ref": "f"}}, "count"), ({"draw": t}, "ns"),
                    ({"add": [1, by]}, "bytes"), ({"sub": [by, 1]}, "bytes"), ({"mod": [{"index": "i"}, t]}, "ns"), ({"neg": by}, "bytes"), ({"mul": [n, by]}, "bytes"),
                    ({"mul": [t, n]}, "ns"), ({"mul": [n, t]}, "ns"), ({"mul": [n, 2]}, "count"), ({"mul": [2, 2]}, None), ({"div": [by, by]}, "count"), ({"div": [by, n]}, "bytes"),
                    ({"ceil_div": [2, by]}, None), ({"cond": {"if": 1, "then": by, "else": 0}}, "bytes"), ({"cond": {"if": 1, "then": 0, "else": t}}, "ns"),
                    ({"table": {"at": 1, "from": [1]}}, "count"), ({"table": {"at": 1, "from": [1], "values": [0, by]}}, "bytes"),
                    ({"table": {"at": 1, "keys": [1], "values": [0], "else": t}}, "ns"), ({"eq": [by, by]}, None)):
        assert d.unit_of(e) == unit, e
    assert (d.value(by), d.value(t), d.value({"mul": [n, 2]}), d.bare(by), d.bare(u)) == ("4 KiB (`by`)", "4.1 µs (`t`)", "8,192 (`n × 2`)", "4 KiB", "4,096")
    assert (d.counted(n, "sample"), d.counted(1, "sample"), d.counted({"param": "hosts"}, "sample")) == ("4,096 samples (`n`)", "1 sample", "`hosts` samples")


def test_the_scale_counts_the_gpus():
    d = lambda **v: describe.Describer({"name": "t", "params": {}, "actors": {}}, v, 3).values["gpus"]   # noqa: E731
    assert (d(), d(tp=2), d(pp=4), d(tp=2, pp=4)) == (3, 6, 12, 24)


def test_a_handle_and_a_table_in_a_formula():
    s = D().sym
    r, i = {"ref": "f"}, {"index": "i"}
    for e, text in (({"size": r}, "size(f)"), ({"size": {"file": {"of": r}}}, "size(file of f)"), ({"size": {"file": {"dataset": "d", "id": i}}}, "size(d[i])"),
                    ({"size": {"file": {"dataset": "d", "id": i, "chunk": 2}}}, "size(d[i] chunk 2)"), ({"size": {"dir": {"dataset": "d", "id": 1}}}, "size(dir d[1])"),
                    ({"size": {"object": {"namespace": "o", "fields": {"k": 1, "j": i}}}}, "size(o{k: 1, j: i})"), ({"size": {"inventory": "d"}}, "size(inventory(d))"),
                    ({"size": {"consume": "d"}}, "size(consume(d))"), ({"size": {"pick": {"dataset": "d"}}}, "size(pick(d))"), ({"offset": {"unit": {"of": r}}}, "offset(unit of f)"),
                    ({"offset": {"unit": {"of": r, "index": 3}}}, "offset(unit 3 of f)"), ({"offset": {"column": {"of": {"unit": {"of": r}}, "index": 1}}}, "offset(column 1 of unit of f)"),
                    ({"table": {"at": i, "from": [0, 8]}}, "table(the band of [0, 8] holding i)"), ({"table": {"at": i, "from": "xs"}}, "table(the band of xs holding i)"),
                    ({"table": {"at": i, "keys": [1, 2], "values": [3, 4], "else": 5}}, "table(the key of [1, 2] equal to i → [3, 4], else 5)"),
                    ({"ceil_div": [{"mul": [i, 2]}, {"add": [i, 1]}]}, "⌈i × 2 / (i + 1)⌉"), ({"ceil_div": [i, {"mul": [i, 2]}]}, "⌈i / (i × 2)⌉"),
                    ({"lt": [{"param": "a"}, 0.5]}, "a < 0.5"), ({"eq": [{"param": "a"}, "x"]}, "a = 'x'"), ({"eq": [{"param": "a"}, True]}, "a = true"), ({"eq": [{"param": "a"}, False]}, "a = false")):
        assert s(e) == text


def test_the_remaining_distributions_are_described():
    d = describe.Describer({"name": "t", "params": {"sz": {"default": {"const": 4096}, "unit": "bytes"}, "mix": {"default": [{"weight": 1, "dist": {"const": 1}}]},
                                                    "big": {"default": True}}, "actors": {}}, {}, 1)
    at_random = {"cond": {"if": {"index": "i"}, "then": {"const": 1}, "else": {"const": 2}}}
    for dist, text in (({"const": 7}, "always 7"), ({"uniform": {"lo": 5, "hi": 6}}, "uniform over 5 to 5"), ({"uniform": {"lo": 0, "hi": {"param": "hosts"}}}, "uniform over [0, `hosts`)"),
                       ({"uniform64": {}}, "a random 64-bit identifier"), ({"empirical": {"values": [1, 2], "weights": [3, 1]}}, "one of 1 (75%), 2 (25%)"),
                       ({"empirical": {"values": list("abcdefg"), "weights": [1] * 7}}, "one of " + ", ".join(f"`{c}` (14.3%)" for c in "abcdefg")),
                       ({"hotset": {"fraction": 0.1, "weight": 0.9}}, "90% of draws over the hottest 10% of the ids (a rank order fixed by the dataset seed), the rest over the others"),
                       ({"mixture": [{"weight": 1, "dist": None}, {"weight": 3, "dist": {"const": 2}}]}, "a mixture: 25% none; 75% always 2"),
                       ({"param": "sz"}, "always 4 KiB (`sz`)"), ({"draw": {"param": "sz"}}, "always 4 KiB (`sz`)"), ({"param": "mix"}, "a mixture: 100% always 1 (`mix`)"),
                       ({"cond": {"if": {"param": "big"}, "then": {"const": 1}, "else": {"const": 2}}}, "always 1"),
                       ({"cond": {"if": {"not": {"param": "big"}}, "then": {"const": 1}, "else": {"const": 2}}}, "always 2"),
                       ({"normal": {"mean": {"param": "hosts"}, "sd": 1}}, "normal, mean `hosts`, standard deviation 1")):
        assert d.dist(dist) == text
    assert [d.dist_short(x) for x in ({"param": "sz"}, {"const": 1}, at_random, {"param": "none"})] == ["sz", "const", "a distribution chosen by a condition", "none"]
    assert d.dist(at_random).startswith("the distribution `") and d.sym({"draw": {"param": "sz"}}) == "draw(sz)"
    # a draw bound by a `let` keeps its parameter's unit
    assert d.let({"name": "x", "value": {"draw": {"param": "sz"}}}) == "`x` is drawn from always 4 KiB (`sz`)." and d.units["x"] == "bytes"
    assert d.let({"name": "y", "value": {"draw": {"const": 3}}}) == "`y` is drawn from always 3."


def test_the_storage_s_answers_are_described():
    """Contract 0.34, in the account and the paragraph, each body one level in."""
    d = D()
    keys = {"index": "j", "count": 3, "workers": "w", "bind": "ok", "body": [STAT]}
    head = "on a worker lane of `w`, the measured group waiting for them; `ok` is the keys whose every answering op succeeded"
    assert d.body([{"answered": keys}]) == [f"- For each of the 3 keys `j` from `0`, {head} (when no run answers: every key):", "  - `stat` `f`."]
    assert d.body([{"answered": {**keys, "from": 2, "plan": "s"}}])[0] == f"- For each of the 3 keys `j` from `2`, {head} (when no run answers: `s`):"
    assert d.gist([{"answered": keys}]) == "on a worker lane, for each key, stat" and d.gist([{"answered": {**keys, "body": []}}]) == ""
    ask = {"op": {"stat": {"file": {"ref": "f"}, "expect": ["ENOENT", "EIO"]}}, "match": {"errno": ["ENOENT", "EIO"]}, "plan": False}
    first = "- `stat` `f` (may fail with ENOENT, EIO), steered by its answer; when it answers ENOENT, EIO (when no run answers: `false`):"
    keep = {"keep": {}}
    assert d.body([{"answer": {**ask, "then": [keep], "else": [STAT]}}]) == [
        first, "  - Keeps the victim in its place, to be taken again at a later pass.", "- Otherwise:", "  - `stat` `f`."]
    assert d.body([{"answer": ask}]) == [first, "  - Nothing."]
    assert d.gist([{"answer": {**ask, "then": [STAT], "else": [{"fsync": {"file": {"ref": "f"}}}]}}]) == "stat, and when it answers ENOENT, EIO, stat, otherwise fsync"
    assert d.gist([{"answer": ask}]) == "stat, and when it answers ENOENT, EIO, nothing"


def test_a_body_is_one_level_in_from_what_holds_it():
    d = D()
    inner = {"cond": {"if": {"index": "i"}, "then": [STAT], "else": [STAT]}}
    evict = {"name": "g", "order": [{"cached": "touched"}], "capacity": 1, "on_evict": {"lanes": 1, "body": [inner]}}
    lines = d.body([{"timeline": {"name": "t", "caches": [evict], "body": [
        {"submit": {"workers": "w", "body": [inner]}}, {"group": {"name": "m", "measure": "m", "body": [inner]}}]}}])
    assert [(len(l) - len(l.lstrip())) // 2 for l in lines] == [0, 1, 2, 3, 2, 3, 1, 2, 3, 2, 3, 1, 2, 3, 2, 3]


def test_what_a_run_of_ops_is_on_is_named_once():
    d = D(datasets={"m": {"access": "map"}})
    lets = [{"let": {"name": n, "value": {"object": {"namespace": n, "fields": {}}}}} for n in "ab"]
    read = lambda at: {"read": {"file": {"ref": "a"}, "len": 1, "offset": at}}   # noqa: E731
    assert d.gist(lets + [read({"add": [8, {"offset": {"ref": "b"}}]})]) == "on an object of `b`, read 1 byte at an offset"
    assert d.gist(lets + [read({"offset": {"unit": {"of": {"ref": "b"}}}})]) == "on an object of `a`, read 1 byte at an offset"
    assert d.gist(lets + [read({"size": {"ref": "b"}})]) == "on an object of `a`, read 1 byte at an offset"


def test_the_edges_of_what_is_said():
    """Each side of the bounds the describer words by: how many values are listed, one of a thing, a rounding."""
    d = D()
    six, seven = ({"empirical": {"values": list(range(1, n + 1)), "weights": [1] * n}} for n in (6, 7))
    assert d.dist(six).startswith("one of 1 (16.7%), 2 (16.7%), ") and d.dist(seven) == "one of 7 weighted values, median 4, 5th–95th percentile 1 to 7, mean 4"
    assert d.dist({"empirical": {"values": [1, 2, 3, 4, 5, 6, 7], "weights": [1, 1, 1, 1, 0, 0, 0]}}) == \
        "one of 7 weighted values, median 2, 5th–95th percentile 1 to 4, mean 2.5"                         # exactly half at 2
    assert describe.amount(1.25, None) == "1.25" and describe.amount(1000.4, None) == "1,000"
    assert d.body([{"loop": {"index": "i", "to": 1, "body": []}}]) == ["- Once, `i` = 0 to 0:"] and d.body([{"loop": {"index": "i", "to": 2, "body": []}}]) == ["- Twice, `i` = 0 to 1:"]
    p = describe.Describer({"name": "t", "params": {"a": {"default": list(range(8))}}, "actors": {}}, {}, 1)
    assert p.parameters()[2] == "| `a` | [0, 1, 2, 3, 4, 5, 6, 7] | same | — |  |"
    assert d.let({"name": "x", "value": {"uniform": {"lo": 0, "hi": 3}}}) == "`x` is drawn from uniform over 0 to 2."
    assert (d.const({"div": [7.0, 2]}), d.const({"ceil_div": [7.0, 2]})) == (3, 4)
    ns = {"o": {"pattern": "{k}", "fields": {"k": "int"}, "size": 1, "seed": 1}}
    assert "### Data" in D(namespaces=ns).account() and "### Data" not in d.account()
    shape = {"datasets": [{"name": "d", "bytes": 1, "files": 2, "directories": 2}], "replicas": 1, "seeds": [1], "stable": True, "moving": [], "ops": 3,
             "counts": {"b": 1, "a": 1, "c": 1}, "bytes_read": 0, "bytes_written": 0, "attributes": {}}
    ds = {"d": {"pattern": "{id}", "layout": "whole", "access": "indexed", "count": 2, "size": {"const": 1}, "seed": 1}}
    said = describe.Describer({"name": "t", "datasets": ds, "actors": {}}, {}, 1, shape=shape)
    text = said.paragraph([])
    assert text.startswith("The abstract `t`. `d` holds 2 samples, one a file (1 byte in 2 files and 2 directories), looked up by id; "), text
    assert "(3 ops: 1 a, 1 b, 1 c; nothing read, nothing written)" in text and "3: 1 `a`, 1 `b`, 1 `c`; nothing read" in "\n".join(said.shape_table())


def test_a_required_parameter_no_case_gives_is_named_and_not_none():
    """RC4 review: a value the job gives read as `none` in a DESCRIPTION.md."""
    doc = {"name": "t", "params": {"batch": {"type": "int", "required": True}, "n": {"type": "int", "default": 4}}, "actors": {}}
    d = describe.Describer(doc, {}, 1)
    assert "none" not in d.value({"param": "batch"}, "count").lower() and "batch" in d.value({"param": "batch"}, "count")
    assert "4" in d.value({"param": "n"}, "count")
    assert "8" in describe.Describer(doc, {"batch": 8}, 1).value({"param": "batch"}, "count")
