"""Forked workers share the parent's heap instead of copying it.

Every worker pool exozippy forks (``_common.fork_pool``: the PTDE pool, the
start evaluator, the wrap-up draw pool, the whitening probe, the seed
polish) inherits the parent's objects copy-on-write.  CPython's cyclic
collector, run in a worker, writes the gc header of every tracked object it
inherited, so without ``gc.freeze()`` across the fork each worker copied
most of the parent's Python heap: ~2.5 GB per worker on a 108-parameter
transit fit, which capped it at 4 workers on a 30 GB machine.
"""

import gc
import os

import pytest

from exozippy.samplers import _common

needs_proc = pytest.mark.skipif(
    not os.path.exists("/proc/self/smaps_rollup"),
    reason="reads /proc/<pid>/smaps_rollup (Linux)",
)

# ~1.2 million small gc-tracked containers, ~150 MB: a stand-in for a
# model's graph and System, large enough that a copy cannot hide in noise.
_HEAP = None


def _private_dirty_mb():
    with open("/proc/self/smaps_rollup") as fh:
        for line in fh:
            if line.startswith("Private_Dirty:"):
                return int(line.split()[1]) / 1024.0
    raise AssertionError("no Private_Dirty line in smaps_rollup")


def _collect_and_measure(_):
    """In a worker: run a full collection, as a worker's own allocations
    eventually do, then report how much of the heap is now private."""
    assert _HEAP is not None  # inherited by fork
    gc.collect()
    return _private_dirty_mb()


@needs_proc
def test_a_full_collection_in_a_worker_does_not_copy_the_parents_heap():
    """
    Given a parent holding ~150 MB of small gc-tracked objects,
    When fork_pool forks two workers and each runs gc.collect(),
    Then each worker's private memory stays far below that size: the
      frozen objects were not scanned, so their pages stayed shared.
      Without the freeze each worker reports ~the whole heap.
    """
    global _HEAP
    _HEAP = [[i] for i in range(1_200_000)]
    try:
        pool = _common.fork_pool(2)
        try:
            private = pool.map(_collect_and_measure, range(2), chunksize=1)
        finally:
            _common._shutdown_pool(pool)
    finally:
        _HEAP = None
    assert max(private) < 40.0, private


def test_the_parent_is_unfrozen_after_the_fork():
    """
    Given fork_pool has forked a pool,
    Then the parent's own objects are collectable again: nothing is left in
      the permanent generation, so garbage the parent made before the fork
      is still freed (a frozen parent would leak every cycle it held).
    """
    pool = _common.fork_pool(2)
    try:
        assert gc.get_freeze_count() == 0
    finally:
        _common._shutdown_pool(pool)
