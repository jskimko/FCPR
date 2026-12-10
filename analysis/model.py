"""Critical-path model of reconfiguration time, split by term.

The input is one entry's CP events (harness/events.py). A phase is the commands up to a run of syncs. The CP issues
commands in order. A push starts when the CP reaches it and its column is free, and ends after a round trip plus its
streamed words. The syncs wait for the pushes, then the CP checks each awaited column. Image loads come between
phases. A dispatch's first load always runs; a later load of the image loaded last is skipped.

Constants (fit.py writes them to <derived>/model/constants.json):
  cmd[kind], cword   per CP command (W, MW, BW, PATCH; UPDREG counts as W), per block-write word
  dist[kind]         extra per W, MW or BW command by target tile, bilinear in column and row
  R                  chain round trip
  wait               per awaited column beyond the first
  stream             per streamed word
  load[w]            image load at array width w
  lrec[class], lword per image record (data, write, masked, nop), per image word
  full_array[rows]   in-band parallel reconfiguration of the whole array, by core rows reached
  delta              in-band parallel reconfiguration at any width
  entry              each entry beyond the first
"""

import collections

CHARGED_AS = {"UPDREG": "W"}
DIST_KINDS = ("W", "MW", "BW")
RECORD_CLASS = {"105": "data", "107": "masked", "108": "write", "111": "nop"}  # CDO DMA write, masked write, write, NOP
ARRAY_COLUMNS = 8
FIRST_CORE_ROW, CORE_ROWS = 2, 4  # core tiles in rows 2 to 5, above the shim row (0) and memory-tile row (1)
# Every bit of CP time goes to one term. cmd includes column checks and extra entries; round_trip is an await's wait
# up to one round trip, stream the rest of it; phi is full_array.
TERMS = ("load", "cmd", "round_trip", "stream", "delta", "phi")


def record_cost(k, records):
    return sum(k["lrec"][RECORD_CLASS[rid]] * n + k["lword"] * words for rid, (n, words) in records.items())


def ends_phase(events, i):
    """Whether events[i] is the last sync of a run of syncs."""
    return events[i][0] == "S" and (i + 1 == len(events) or events[i + 1][0] != "S")


def phases(events):
    """(columns awaited, has a control chain) per phase of an entry; a sync ["S", col, ncol, row] awaits columns col
    to col + ncol - 1."""
    out, awaited, control = [], set(), False
    for i, event in enumerate(events):
        if event[0] == "P" and event[2] == 1:
            control = True
        elif event[0] == "S":
            awaited |= set(range(event[1], event[1] + event[2]))
            if ends_phase(events, i):
                out.append((awaited, control))
                awaited, control = set(), False
    return out


def all_column_phase(entries):
    """(P, F): whether one phase awaits control chains on every column the design's data uses, and whether the design
    spans the whole array."""
    data_cols = {event[1] for events in entries for event in events if event[0] == "P" and event[2] == 0}
    in_band = bool(data_cols) and any(
        data_cols <= awaited and control for events in entries for awaited, control in phases(events)
    )
    return in_band, in_band and len(data_cols) == ARRAY_COLUMNS


def entry_terms(events, k, w, resident=None):
    """CP time of one entry, also split by TERMS. Returns (time, image left loaded, {term: time})."""
    clock, chain_done, terms, awaited = 0.0, {}, collections.Counter(), 0
    for i, event in enumerate(events):
        kind = event[0]
        if kind == "L":
            _, _sha1, records, image = event
            if image != resident:
                cost = k["load"][str(w)] + record_cost(k, records)
                clock += cost
                terms["load"] += cost
            resident = image
        elif kind == "H":
            _, words, commands, by_column = event
            cost = sum(k["cmd"][CHARGED_AS.get(c, c)] * n for c, n in commands.items()) + k["cword"] * words.get(
                "BW", 0
            )
            clock += cost
            tile_cost = sum(
                k["dist"][charged]["col"] * int(col) * n
                + (k["dist"][charged]["row"] + k["dist"][charged]["x"] * int(col)) * row_sum
                for col, kinds in by_column.items()
                for c, (n, _words, row_sum) in kinds.items()
                if (charged := CHARGED_AS.get(c, c)) in DIST_KINDS
            )
            clock += tile_cost
            terms["cmd"] += cost + tile_cost
        elif kind == "P":
            _, col, _control, _nbds, words = event[:5]
            chain_done[col] = max(clock, chain_done.get(col, 0.0)) + k["R"] + k["stream"] * words
        elif kind == "S":
            _, col, ncol, _row = event
            awaited += ncol
            done = chain_done.get(col, 0.0)
            if done > clock:
                terms["round_trip"] += min(done - clock, k["R"])
                terms["stream"] += done - clock - min(done - clock, k["R"])
                clock = done
            if ends_phase(events, i):  # check each awaited column
                cost = k["wait"] * (awaited - 1)
                clock += cost
                terms["cmd"] += cost
                awaited = 0
    return clock, resident, terms


def dispatch_terms(entries, k, w, rows=None):
    """(time, {term: time}) of one dispatch of several entries. rows: the core rows the configuration reaches, which
    keys full_array."""
    time, terms, resident = 0.0, collections.Counter(), None
    for events in entries:
        entry_time, resident, entry = entry_terms(events, k, w, resident)
        time += entry_time
        terms.update(entry)
    in_band, whole_array = all_column_phase(entries)
    if in_band:
        time += k["delta"]
        terms["delta"] += k["delta"]
    if whole_array:
        time += k["full_array"][str(rows)]
        terms["phi"] += k["full_array"][str(rows)]
    terms["cmd"] += k["entry"] * (len(entries) - 1)
    return time + k["entry"] * (len(entries) - 1), terms


def dispatch_time(entries, k, w, rows=None):
    return dispatch_terms(entries, k, w, rows)[0]
