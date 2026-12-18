"""The globs of `name_matches` (contract 0.43, rule V51): parsed and matched as
`schema/check.py` and the runner's `glob.rs` do; a test holds the three to the same cases."""


def glob_parse(text: str):
    """The pieces of a `name_matches` glob (contract 0.43, V51), or why it is none: `*` any run,
    `?` one character, `[...]` one of a class (`[!...]` one outside it, `a-z` a range, a `]` first
    a member); no escapes. As the runner's `glob.rs`."""
    if text == "":
        return None, "an empty glob"
    out, i = [], 0
    while i < len(text):
        c = text[i]
        if c == "*":
            if not out or out[-1] != ("*",):
                out.append(("*",))
            i += 1
        elif c == "?":
            out.append(("?",))
            i += 1
        elif c == "[":
            j = i + 1
            neg = j < len(text) and text[j] == "!"
            if neg:
                j += 1
            start, ranges = j, []
            while True:
                if j >= len(text):
                    return None, f"an unterminated class at character {i + 1}"
                if text[j] == "]" and j > start:
                    break
                if j + 2 < len(text) and text[j + 1] == "-" and text[j + 2] != "]":
                    ranges.append((text[j], text[j + 2]))
                    j += 3
                else:
                    ranges.append((text[j], text[j]))
                    j += 1
            out.append(("[", tuple(ranges), neg))
            i = j + 1
        else:
            out.append(("c", c))
            i += 1
    return out, None


def glob_matches(pieces, name: str) -> bool:
    """Whether `name`, the whole of it, matches parsed glob `pieces`. As the runner's."""
    pi = ni = 0
    star = None
    while ni < len(name):
        step = False
        if pi < len(pieces):
            q = pieces[pi]
            if q[0] == "*":
                star = (pi, ni)
                pi += 1
                continue
            if q[0] == "?":
                step = True
            elif q[0] == "c":
                step = q[1] == name[ni]
            else:
                step = any(lo <= name[ni] <= hi for lo, hi in q[1]) != q[2]
        if step:
            pi += 1
            ni += 1
        elif star is not None:
            pi, ni = star[0] + 1, star[1] + 1
            star = (star[0], star[1] + 1)
        else:
            return False
    return all(q[0] == "*" for q in pieces[pi:])
