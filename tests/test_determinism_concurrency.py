"""Determinism + thread/process safety: identical inputs always give bit-identical outputs."""
import hashlib
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import replace
from datetime import date
from decimal import Decimal as D

from bondengine.cli import _prep, _prep_compact
from bondengine.pricing import dirty_from_yield, prepare, yield_from_dirty
from bondengine.sample import random_term_sheets

VAL = date(2026, 12, 4)


def digest(items):
    return hashlib.sha256("|".join(map(str, items)).encode()).hexdigest()


def test_repeat_runs_identical():
    a = digest(_prep((t, VAL)).amounts for t in random_term_sheets(60, 5, VAL))
    b = digest(_prep((t, VAL)).amounts for t in random_term_sheets(60, 5, VAL))
    assert a == b


def test_thread_pool_equals_serial():
    sheets = random_term_sheets(80, 6, VAL)
    prepared = [_prep((t, VAL)) for t in sheets]
    def work(p):
        return str(yield_from_dirty(p, dirty_from_yield(p, D("0.0731"))))
    serial = [work(p) for p in prepared]
    with ThreadPoolExecutor(8) as ex:                          # shared immutable inputs, per-thread decimal contexts
        threaded = list(ex.map(work, prepared * 3))
    assert threaded == serial * 3


def test_process_pool_equals_serial():
    sheets = random_term_sheets(120, 7, VAL)
    serial = [_prep((t, VAL)).compact() for t in sheets]
    with ProcessPoolExecutor(4) as ex:
        par = list(ex.map(_prep_compact, [(replace(t), VAL) for t in sheets], chunksize=8))
    assert par == serial


def test_inputs_not_mutated_by_pricing():
    ts = random_term_sheets(1, 8, VAL)[0]
    before = repr(ts)
    prepare(ts, ts.settlement_date(VAL))
    assert repr(ts) == before
