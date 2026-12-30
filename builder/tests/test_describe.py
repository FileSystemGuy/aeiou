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


def test_a_dataset_s_directories_are_counted_from_its_pattern():
    def dirs(pattern, **a):
        return D(datasets={"d": {"pattern": pattern, "layout": "whole", "count": 95, **a}}).dirs("d")
    assert [dirs(p) for p in ("{id}", "d/{id}", "d/{id div 10}/{id}", "d/{id mod 7}/{id}", "d/{id mod 100}/{id}", "d/{id}/x")] == [0, 1, 10, 7, 95, 95]
    assert dirs("d/{id div 10}/{id}", layout="compound", samples_per_file=3) == 4        # of its 32 files
    assert dirs("d/{id div 50}/{id div 10}/{id}") is None                               # two levels: not one formula (it said 2)
