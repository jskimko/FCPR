"""Rules of model.py on hand-built event streams.

test_model.py
"""

import math

import model
import predict

K = {
    "cmd": {"W": 0.1, "MW": 0.2, "BW": 0.3, "PATCH": 0.4},
    "cword": 0.01,
    "R": 2.0,
    "wait": 0.5,
    "stream": 0.001,
    "load": {str(w): 30.0 + w for w in range(1, 9)},
    "lrec": {"data": 1.0, "write": 0.6, "masked": 1.4, "nop": 0.2},
    "lword": 0.002,
    "full_array": {"1": 2.0, "4": 9.0},
    "delta": 1.5,
    "entry": 5.0,
    "dist": {kind: {"col": 0.0, "row": 0.0, "x": 0.0} for kind in model.DIST_KINDS},
}
EMPTY0, EMPTY1 = ["L", "s", {"111": [3, 0]}, "empty_0"], ["L", "s", {"111": [3, 0]}, "empty_1"]
EMPTY = 38.0 + 3 * 0.2  # an executed load of the empty image at width 8


def close(a, b):
    return math.isclose(a, b, abs_tol=1e-9)


def entry_time(events, k=K):
    return model.entry_terms(events, k, 8)[0]


def push(col, control, words=1):
    return ["P", col, control, 1, words, 0, 1]


def sync(col):
    return ["S", col, 1, 0]


def test_first_load_executes():
    # nothing is resident at a dispatch's start, so its first load executes whatever the previous dispatch loaded
    assert close(model.dispatch_time([[EMPTY0]], K, 8), EMPTY)


def test_repeat_within_dispatch_is_free():
    t = model.dispatch_time([[EMPTY0, EMPTY0, EMPTY1, EMPTY1]], K, 8)
    assert close(t, 2 * EMPTY)


def test_record_classes():
    img = ["L", "s", {"105": [2, 100], "107": [1, 4], "108": [3, 9], "111": [1, 0]}, "img"]
    t = model.dispatch_time([[img]], K, 1)
    assert close(t, 31.0 + 2 * 1.0 + 1.4 + 3 * 0.6 + 0.2 + 0.002 * 113)


def test_commands_by_kind():
    ev = [["H", {"BW": 40, "UPDREG": 1}, {"W": 2, "MW": 1, "BW": 3, "PATCH": 1, "UPDREG": 1}, {}]]
    assert close(entry_time(ev), 3 * 0.1 + 0.2 + 3 * 0.3 + 0.4 + 40 * 0.01)  # an UPDREG is charged as a write


def test_wait_after_completion():
    # two columns pushed in one phase: the CP waits for the later chain, then checks one extra column
    ev = [push(0, 1, 100), push(1, 1, 0), sync(0), sync(1)]
    assert close(entry_time(ev), 2.0 + 100 * 0.001 + 0.5)


def test_commands_hide_the_chain():
    # commands after the push that outlast the chain leave nothing to wait for
    commands = ["H", {}, {"W": 30}, {}]
    ev = [push(0, 1, 100), commands, sync(0)]
    assert close(entry_time(ev), 30 * 0.1)
    # and a chain that outlasts them is waited for from its push
    ev = [push(0, 1, 2000), commands, sync(0)]
    assert close(entry_time(ev), 2.0 + 2000 * 0.001)


def test_one_stream_rate():
    # multicast words stream at the unicast rate
    uni = [push(0, 1, 100), sync(0)]
    span = [["P", 0, 1, 1, 100, 0, 8, 1, 100], sync(0)]
    assert close(entry_time(uni), entry_time(span))


def full_array_dispatch(data_cols, awaited):
    ev = [push(c, 0) for c in range(data_cols)]
    ev += [push(c, 1) for c in range(awaited)] + [sync(c) for c in range(awaited)]
    return [ev]


def test_full_array():
    base = full_array_dispatch(8, 8)
    k0 = dict(K, full_array={"1": 0.0, "4": 0.0}, delta=0.0)
    # delta plus the whole-array cost by the dispatch's core rows
    for rows, cost in ((1, 2.0), (4, 9.0)):
        assert close(model.dispatch_time(base, K, 8, rows) - model.dispatch_time(base, k0, 8, rows), 1.5 + cost)
    # a narrower design with parallel columns: delta only, at any width
    for cols in (1, 3, 7):
        d = full_array_dispatch(cols, cols)
        assert close(model.dispatch_time(d, K, 8, 4) - model.dispatch_time(d, k0, 8, 4), 1.5)
    # control chains awaited one column at a time, or no control chain: neither
    serial = [[x for c in range(8) for x in (push(c, 1), sync(c))] + [push(c, 0) for c in range(8)]]
    data_only = [[push(c, 0) for c in range(8)] + [sync(c) for c in range(8)]]
    for d in (serial, data_only):
        assert close(model.dispatch_time(d, K, 8, 4), model.dispatch_time(d, k0, 8, 4))


def test_all_column_phase_across_entries():
    # the design's data columns are those of every entry; one entry's phase must await as many control chains
    data = [push(c, 0) for c in range(8)]
    four = [push(c, 1) for c in range(4)] + [sync(c) for c in range(4)]
    eight = [push(c, 1) for c in range(8)] + [sync(c) for c in range(8)]
    assert model.all_column_phase([four, data]) == (False, False)
    assert model.all_column_phase([four, eight, data]) == (True, True)
    assert model.all_column_phase([[push(c, 0) for c in range(4)], four]) == (True, False)


def test_terms_sum_to_the_time():
    ev = [
        EMPTY0,
        ["H", {"BW": 40}, {"W": 2, "BW": 3}, {"3": {"W": [2, 0, 2]}}],
        push(0, 1, 3000),
        push(1, 1, 0),
        sync(0),
        sync(1),
    ]
    k = dict(K, dist=dict(K["dist"], W={"col": 0.01, "row": 0.02, "x": 0.001}))
    entries = [ev, [push(c, 0) for c in range(2)]]
    time, terms = model.dispatch_terms(entries, k, 8, 4)
    assert set(terms) <= set(model.TERMS)
    assert close(sum(terms.values()), time)
    assert close(terms["round_trip"], 2.0) and close(terms["stream"], 3000 * 0.001)


def test_dispatch_rows():
    # distinct core rows over the dispatch's entries; a data entry reaches none
    build = {"_rows": {"a": [2, [2, 3]], "b": [2, [3, 4]], "a_data": [0, []]}}
    assert predict.dispatch_rows(build, ["a", "b"]) == 3
    assert predict.dispatch_rows(build, ["a_data"]) == 0


def test_entries():
    t = model.dispatch_time([[], [], []], K, 8)
    assert t == 10.0


DIST = dict(
    K,
    dist={
        "W": {"col": 0.01, "row": 0.02, "x": 0.001},
        "MW": {"col": 0.03, "row": 0.0, "x": 0.0},
        "BW": {"col": 0.0, "row": 0.0, "x": 0.0},
    },
)


def test_distance():
    """W at column 3 (two commands, core rows sum (r - 2) = 2) and an MW at column 1."""
    ev = [["H", {}, {"W": 2, "MW": 1, "PATCH": 1}, {"3": {"W": [2, 0, 2], "PATCH": [1, 0, 0]}, "1": {"MW": [1, 0, 0]}}]]
    base = entry_time(ev)  # zero dist constants
    assert close(base, 2 * 0.1 + 0.2 + 0.4)
    # col c per command, row (r - 2) and x c (r - 2) per core-tile command; PATCH takes no distance
    assert close(entry_time(ev, DIST) - base, 0.01 * 3 * 2 + 0.03 * 1 + 0.02 * 2 + 0.001 * 3 * 2)


def test_distance_in_place():
    # a tile's distance is charged with its command, so after a push it overlaps the chain too
    write = ["H", {}, {"W": 1}, {"0": {"W": [1, 0, 3]}}]
    assert close(entry_time([push(0, 1, 3000), write, sync(0)], DIST), 2.0 + 3.0)
    assert close(entry_time([write, push(0, 1, 3000), sync(0)], DIST), 0.1 + 0.06 + 2.0 + 3.0)


if __name__ == "__main__":
    for name, f in sorted(globals().items()):
        if name.startswith("test_"):
            f()
            print("ok", name)
