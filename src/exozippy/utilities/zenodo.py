"""Fetch-verify-cache core for the large data files we host on Zenodo.

Some of the data EXOZIPPy needs is far too large to ship in the package --
the NextGen R = 150 model spectra (~250 MB) the SED figure draws, the
R = 20000 spectra that synthesize bolometric corrections for filters with
no precomputed BC table, the precomputed NextGen BC tables
themselves (~96 MB), the MIST EEP track grid (~128 MB) the evolutionary
model interpolates, and the Claret limb-darkening tables (~1.5 MB). All are
git-ignored, fetched on first use, and cached in place.
``fetch_every_record()`` fetches every registered record at once, each
through its owning loader (``zenodo_assets.OWNERS``); the test suite's
prewarm and CI's download cache are built on it (docs/testing.md).

This module owns the mechanics; the pins (every record id, file, size and
md5) live in ``utilities/zenodo_assets.py``, and each caller asks it for the
files it needs (review 4.9.2). It lives
under ``utilities/`` rather than inside a component because its callers
(``components/sed/plot_spectra.py``, ``models/NextGen/bc_tables.py`` and
``models/MIST/eep_grid.py``) sit in different trees and a cross-component
import would be the wrong dependency.
Uploading (draft, verify, pin the published record) is
``scripts/zenodo_publish.py``; the workflow is in ``docs/zenodo.md``.
Note it is deliberately NOT a registry utility: it has no ``build_parser`` /
``main`` pair and is never surfaced by ``Component.get_utilities()``.

Integrity is enforced, because the failure mode without it is silent and
lasting: urlretrieve happily writes a truncated body to the destination, and
every later run then reads that half-file. It surfaced once as
``pandas.errors.ParserError: EOF inside string starting at row 11248``, in a
test that has nothing to do with downloading. So:

* a cached file is size-checked on every call (cheap, and truncation -- the
  observed failure -- always changes the size);
* a download lands on a .part file, is checked for size AND md5, and only
  then atomically renamed into place, so an interrupted fetch can never be
  mistaken for a cached one;
* a corrupt cached file is re-fetched rather than raising, since the recovery
  is unambiguous;
* a transfer is bounded: every socket read times out after
  ``_DOWNLOAD_TIMEOUT`` of silence, and one that trickles below
  ``_PROGRESS_FLOOR`` per ``_PROGRESS_WINDOW`` is abandoned, so the retry
  ladder gets a fresh connection instead of the caller hanging.

Machine-level shared cache
--------------------------
The destination directory is derived from the *source tree*
(``DEFAULT_MODEL_ROOT = source_code_dir / "models"``, ``EEP_GRID_DIR``), so
every git worktree and every checkout is a separate destination. During
development that means re-fetching a quarter-gigabyte from a free academic
host once per worktree, which is both slow and rude.

So a machine-level cache sits *behind* this function, keyed by the asset's
pinned md5, under ``$XDG_CACHE_HOME/exozippy/downloads`` (default
``~/.cache/exozippy/downloads``). It does not change where callers read
from: the destination is still populated, it is just populated by a hard
link from the cache instead of by a download. Properties:

* **Verified on adoption.** A cache entry is only published after the full
  size+md5 check, by atomic rename, and its md5 is re-checked in full every
  time it is linked into a new destination. A corrupt shared entry is
  discarded and re-fetched rather than propagated to every worktree at once
  -- a shared cache concentrates that risk, so it gets the stronger check.
* **Hard link, copy only if forced.** ``os.link`` first, so N worktrees cost
  one copy on disk and one file in the quota; any ``OSError`` (a
  cross-device ``EXDEV`` being the expected one) falls back to
  ``shutil.copyfile``. Entries are published mode 0444 so an in-place write
  through one of the links cannot corrupt the shared copy.
* **Concurrency-safe.** Fetches of the same asset serialize on an
  ``flock``-ed lock file next to the entry (auto-released if the holder
  dies), so parallel agents download it once; and even with no working lock
  the publish is an atomic rename of a fully verified file, so the worst
  case is duplicate work, never a torn entry.
* **Never fatal.** An unset home, an unwritable or full cache directory, a
  filesystem with no ``flock`` -- each degrades to exactly the old
  behaviour (download straight to the destination) with one warning.
* **Adopts what is already there.** A destination that already holds the
  asset at the pinned size and md5 is hard-linked *into* the cache, so an
  existing checkout seeds the machine cache for every later worktree with
  no network access at all.

Set ``EXOZIPPY_CACHE_DIR`` to relocate the cache (small home quota, shared
scratch), or to an empty string / ``none`` / ``off`` / ``0`` to switch it
off. Entries are keyed by content hash, so a re-uploaded asset simply gets a
new entry; the stale one is inert and safe to delete by hand.
"""

from __future__ import annotations

import contextlib
import errno
import hashlib
import logging
import os
import shutil
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Callable, Iterator, Mapping

try:  # POSIX only; the cache is correct without it, just less efficient.
    import fcntl
except ImportError:  # pragma: no cover - Windows
    fcntl = None  # type: ignore[assignment]

logger = logging.getLogger(__name__)

# Zenodo is a free academic host and 5xx-es under load. Four attempts with
# doubling backoff spans ~35s, which covers the transient gateway errors seen
# in CI without making a genuinely dead URL take minutes to report.
_DOWNLOAD_ATTEMPTS = 4
_RETRY_BACKOFF = 5  # seconds; doubles each attempt
# Zenodo also refuses a burst of requests with a 4xx, not only a 5xx: 429
# (Too Many Requests) and 403 (Forbidden). A 403 failed one CI shard of #614
# while every other shard fetched the same freshly published files, i.e. a
# rate limit, not a permission. Both are retried like a 5xx; every other 4xx
# (404 above all) is a wrong URL or record and is raised at once.
_RETRYABLE_CLIENT_ERRORS = frozenset({403, 429})
# A Retry-After header (seconds) is honored when it asks for longer than the
# backoff step, up to this cap, so a server-requested pause is never ignored
# and never stalls a fit for minutes.
_RETRY_AFTER_CAP = 60  # seconds

# Socket timeout for the download, applied to the connect AND to every
# individual read. It is NOT a budget for the whole transfer: a healthy 250 MB
# download delivers a chunk every few milliseconds, so this only fires when the
# far end has genuinely gone quiet. Without it a stalled (as opposed to
# erroring) connection blocks forever inside stage 1a of a fit, and the retry
# ladder below never engages because no exception is ever raised.
_DOWNLOAD_TIMEOUT = 60.0  # seconds of silence before the socket errors
_DOWNLOAD_CHUNK = 1 << 20  # bytes per read

# Progress floor, for the stall the socket timeout cannot see: a peer that
# keeps the connection alive with a trickle never goes quiet for
# _DOWNLOAD_TIMEOUT, so every read succeeds and the transfer runs for as long
# as the caller lets it. Observed on CI: the 128 MB MIST grid was still inside
# one read when pytest-timeout killed the test at 600 s, on two runners at
# once, while the same test took 9 s locally. An attempt that moves fewer
# than _PROGRESS_FLOOR bytes in any _PROGRESS_WINDOW is abandoned with a
# TimeoutError naming the rate, and the retry ladder opens a fresh
# connection. The floor (~34 KiB/s) is far below any link that could fetch
# these files in useful time, so it never cuts off a slow-but-real download.
_PROGRESS_WINDOW = 120.0  # seconds
_PROGRESS_FLOOR = 4 << 20  # bytes per window

# Shared-cache configuration.
_CACHE_ENV = "EXOZIPPY_CACHE_DIR"
_CACHE_APP_DIR = "exozippy"
_CACHE_SUBDIR = "downloads"
_CACHE_OFF_VALUES = frozenset({"", "0", "off", "none", "false"})

# How long to wait for another process to finish fetching the same asset
# before giving up on the lock and fetching it ourselves. Generous, because
# what we are waiting on is a 250 MB download on someone else's link; and
# proceeding without the lock is safe (see _publish), only wasteful.
_LOCK_TIMEOUT = 900.0  # seconds
_LOCK_POLL = 0.5  # seconds

# Set once, per process, the first time the cache proves unusable. Every
# later call then goes straight down the old download-to-destination path
# instead of re-discovering the same broken directory (and re-warning).
_cache_disabled_reason: str | None = None

# (destination, md5) pairs whose adoption into the cache has already been
# attempted this process. Adoption costs a full md5 of a file we are
# otherwise happy to trust on its size alone, so it happens at most once.
_adoption_attempted: set[tuple[str, str]] = set()


def _host(meta: Mapping[str, object]) -> str:
    """The server an asset comes from, for messages (Zenodo, or e.g. the
    OGLE archive for a third-party file exozippy-mkdust reads)."""
    return urllib.parse.urlparse(str(meta["url"])).netloc


def _md5(path: Path, chunk: int = 1 << 20) -> str:
    """Streaming md5 of a file (the spectra grid is ~250 MB)."""
    h = hashlib.md5()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


# --- the machine-level shared cache ---------------------------------------


def shared_cache_root() -> Path | None:
    """Where the machine-level cache lives, or None if it is switched off.

    ``EXOZIPPY_CACHE_DIR`` wins; otherwise the XDG convention
    (``$XDG_CACHE_HOME/exozippy``, falling back to ``~/.cache/exozippy``).
    Nothing is created here -- this is a pure path computation, so callers
    and tests can ask the question without side effects.

    XDG is a POSIX convention with no Windows equivalent: there is no
    ``XDG_CACHE_HOME`` there and the fallback would put a Unix-shaped
    ``~/.cache`` in a Windows home directory.  Native Windows wants
    ``%LOCALAPPDATA%``, i.e. a ``sys.platform`` branch rather than another
    fallback.  Not done, because native Windows does not work for larger
    reasons (the samplers need ``fork``); logged with the rest of them in
    ``docs/windows-native.md``, and ``EXOZIPPY_CACHE_DIR`` overrides all of
    this in the meantime.
    """
    override = os.environ.get(_CACHE_ENV)
    if override is not None:
        if override.strip().lower() in _CACHE_OFF_VALUES:
            return None
        return Path(override.strip()).expanduser()

    xdg = os.environ.get("XDG_CACHE_HOME", "").strip()
    try:
        base = Path(xdg).expanduser() if xdg else Path.home() / ".cache"
    except RuntimeError:  # pragma: no cover - no home directory at all
        return None
    return base / _CACHE_APP_DIR


def _disable_cache(reason: str) -> None:
    """Latch the cache off for this process, warning once."""
    global _cache_disabled_reason
    if _cache_disabled_reason is None:
        _cache_disabled_reason = reason
        logger.warning(
            "Shared download cache unavailable (%s). Falling back to "
            "downloading into the destination directory; set %s to a "
            "writable path to re-enable it.",
            reason,
            _CACHE_ENV,
        )


def _cache_dir() -> Path | None:
    """The cache directory, created and writable, or None if unusable."""
    if _cache_disabled_reason is not None:
        return None
    root = shared_cache_root()
    if root is None:
        return None
    path = root / _CACHE_SUBDIR
    try:
        path.mkdir(parents=True, exist_ok=True)
        if not os.access(path, os.W_OK | os.X_OK):
            raise PermissionError(f"{path} is not writable")
    except OSError as e:
        _disable_cache(str(e))
        return None
    return path


def _entry_path(
    cache: Path, filename: str, meta: Mapping[str, object]
) -> Path:
    """Cache path for an asset: content-addressed, but still readable.

    Keyed by the pinned md5 so two assets can never collide and a
    re-uploaded file gets a fresh entry; suffixed with the filename so the
    directory can be understood by a human with ``ls``.
    """
    return cache / f"{meta['md5']}-{Path(filename).name}"


@contextlib.contextmanager
def _entry_lock(entry: Path) -> Iterator[None]:
    """Serialize fetches of one asset across processes, best effort.

    An exclusive ``flock`` on ``<entry>.lock``, polled so a stuck holder
    cannot wedge a fit forever. The kernel drops the lock when the holder
    exits, crashed or not, so there is no stale-lock recovery to get wrong.
    Losing the lock (no fcntl, a filesystem that ignores it, the timeout) is
    not an error: the publish path is safe without it, and the only cost is
    a duplicated download.
    """
    if fcntl is None:
        yield
        return

    lock_path = entry.with_name(entry.name + ".lock")
    fd = None
    try:
        fd = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o644)
        deadline = time.monotonic() + _LOCK_TIMEOUT
        while True:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except OSError as e:
                if e.errno not in (
                    errno.EACCES,
                    errno.EAGAIN,
                    errno.EWOULDBLOCK,
                ):
                    # Not "somebody else holds it" but "this filesystem does
                    # not do locks" (ENOLCK, EOPNOTSUPP, ...). Polling that
                    # for 15 minutes would be a hang, so proceed unlocked.
                    logger.debug("flock unsupported on %s (%s)", lock_path, e)
                    break
                if time.monotonic() >= deadline:
                    logger.warning(
                        "Waited %.0fs for another process to fetch %s; "
                        "fetching it ourselves.",
                        _LOCK_TIMEOUT,
                        entry.name,
                    )
                    break
                time.sleep(_LOCK_POLL)
    except OSError as e:
        logger.debug("No lock on %s (%s); proceeding unlocked.", entry, e)

    try:
        yield
    finally:
        if fd is not None:
            with contextlib.suppress(OSError):
                fcntl.flock(fd, fcntl.LOCK_UN)
            with contextlib.suppress(OSError):
                os.close(fd)


def _entry_is_intact(entry: Path, meta: Mapping[str, object]) -> bool:
    """Full size+md5 verification of a shared-cache entry.

    Deliberately stricter than the destination's size-only check: one
    corrupt entry here would be linked into every worktree on the machine,
    and the md5 is read once per destination, not once per run.
    """
    try:
        if entry.stat().st_size != meta["size"]:
            logger.warning(
                "Shared cache entry %s is the wrong size; discarding it.",
                entry,
            )
            return False
        if _md5(entry) != meta["md5"]:
            logger.warning(
                "Shared cache entry %s fails its md5 check; discarding it.",
                entry,
            )
            return False
    except OSError as e:
        logger.warning("Cannot read shared cache entry %s: %s", entry, e)
        return False
    return True


def _discard_entry(entry: Path) -> None:
    """Remove a cache entry that failed verification, best effort."""
    with contextlib.suppress(OSError):
        entry.unlink(missing_ok=True)


def _publish(source: Path, entry: Path) -> bool:
    """Move a verified file into the cache as `entry`.

    `source` must already have passed size+md5 and must live in the cache
    directory, so the rename is atomic: a concurrent reader sees either no
    entry or a complete, verified one, never a partial write. Two processes
    publishing the same asset simply overwrite identical bytes.
    """
    try:
        with contextlib.suppress(OSError):
            os.chmod(source, 0o444)  # a shared copy is nobody's scratch file
        os.replace(source, entry)
        return True
    except OSError as e:
        logger.warning(
            "Could not populate the shared cache at %s: %s", entry, e
        )
        return False


def _link_into(entry: Path, dest: Path, meta: Mapping[str, object]) -> bool:
    """Materialize `entry` at `dest`; hard link if possible, else copy.

    Staged under a temporary name in the destination directory and renamed,
    for the same reason the download is: a half-copied file must never be
    reachable at the destination path. A hard link is the same inode as the
    already-verified entry and so is intact by construction; a copy is fresh
    bytes and gets the same md5 check a fresh download would have got.
    """
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=dest.parent, prefix=dest.name + ".", suffix=".link"
    )
    os.close(fd)
    tmp = Path(tmp_name)
    try:
        tmp.unlink()  # os.link refuses an existing target
        try:
            os.link(entry, tmp)
            how = "hard link"
        except OSError as e:
            # EXDEV (cache and destination on different filesystems) is the
            # expected case; EPERM/EMLINK/EOPNOTSUPP happen on some network
            # and container filesystems. All of them mean the same thing
            # here: we have to spend the disk.
            logger.debug(
                "Hard link %s -> %s failed (%s); copying.", entry, tmp, e
            )
            shutil.copyfile(entry, tmp)
            how = f"copy ({e.strerror or e})"
            if _md5(tmp) != meta["md5"]:
                raise OSError(f"the copy of {entry} at {tmp} is corrupt")
        if tmp.stat().st_size != meta["size"]:
            raise OSError(f"{tmp} is short after {how}")
        os.replace(tmp, dest)
        if how == "hard link":
            logger.debug(
                "Linked %s from the shared cache (hard link).", dest.name
            )
        else:
            # Worth saying: st_dev is not a reliable test here (an automounted
            # NFS home can report the same st_dev as a local disk while still
            # refusing the link), so the only honest detection is to try it --
            # and the user is the one who can fix it, by co-locating the cache.
            logger.info(
                "Copied %s from the shared cache (%s). Set %s to a directory "
                "on the same filesystem as %s to hard-link instead, so every "
                "checkout shares one copy on disk.",
                dest.name,
                how,
                _CACHE_ENV,
                dest.parent,
            )
        return True
    except OSError as e:
        logger.warning(
            "Could not materialize %s from the shared cache: %s", dest, e
        )
        return False
    finally:
        with contextlib.suppress(OSError):
            tmp.unlink(missing_ok=True)


def _adopt_destination(
    dest: Path, filename: str, meta: Mapping[str, object]
) -> None:
    """Seed the cache from a destination that already holds the asset.

    An existing checkout typically has these files already. Verifying one
    locally (an md5, once per process) is far cheaper than re-downloading a
    quarter-gigabyte, so the first run in such a tree populates the machine
    cache for every later worktree with no network access at all.
    """
    cache = _cache_dir()
    if cache is None:
        return
    entry = _entry_path(cache, filename, meta)
    key = (str(dest), str(meta["md5"]))
    if key in _adoption_attempted or entry.exists():
        return
    _adoption_attempted.add(key)

    if _md5(dest) != meta["md5"]:
        logger.warning(
            "%s is the pinned size but not the pinned md5. Leaving it alone "
            "(it is what this tree has always used) but NOT adopting it into "
            "the shared cache. Delete it to force a clean re-download.",
            dest,
        )
        return

    with _entry_lock(entry):
        if entry.exists():
            return
        fd, tmp_name = tempfile.mkstemp(
            dir=cache, prefix=Path(filename).name + ".", suffix=".adopt"
        )
        os.close(fd)
        tmp = Path(tmp_name)
        try:
            tmp.unlink()
            try:
                os.link(dest, tmp)
            except OSError:
                # Same rule as _link_into: a copy is new bytes, so it is
                # re-verified before it can become the entry every worktree
                # on this machine will link to.
                shutil.copyfile(dest, tmp)
                if _md5(tmp) != meta["md5"]:
                    raise OSError(f"the copy of {dest} at {tmp} is corrupt")
            if _publish(tmp, entry):
                logger.debug(
                    "Adopted the existing %s into the shared cache at %s.",
                    dest.name,
                    entry,
                )
        except OSError as e:
            logger.warning(
                "Could not adopt %s into the shared cache: %s", dest, e
            )
        finally:
            with contextlib.suppress(OSError):
                tmp.unlink(missing_ok=True)


# --- downloading -----------------------------------------------------------


def _urlretrieve(url: str, dest: Path) -> None:
    """Fetch `url` onto `dest`, with a socket timeout on every read.

    This is `urllib.request.urlretrieve` with the one thing it cannot be
    given: a timeout.  urlretrieve has no timeout parameter and no way to
    reach the socket it opens, so a connection that STALLS rather than
    erroring hangs the caller forever -- inside stage 1a of a fit, with the
    retry ladder in `_download_verified` never engaging because nothing was
    ever raised.  `urlopen(timeout=)` sets the timeout on the connect and on
    each individual read, so a quiet peer raises (a `URLError` wrapping
    `TimeoutError`, or a bare `TimeoutError` mid-body) and the ladder can do
    its job.

    A partial body left behind by a mid-transfer failure is the caller's to
    clean up -- exactly as it is for urlretrieve, whose truncated writes are
    what the size/md5 checks exist to catch.
    """
    with urllib.request.urlopen(url, timeout=_DOWNLOAD_TIMEOUT) as response:
        with open(dest, "wb") as handle:
            _copy_with_progress_floor(response, handle, url)


def _copy_with_progress_floor(response, handle, url: str) -> None:
    """Copy `response` to `handle`, raising if progress falls below the floor.

    The per-read socket timeout catches a peer that goes silent; this
    catches one that trickles (see _PROGRESS_FLOOR). Measured per window
    rather than as an average from the start, so a fast start cannot bank
    credit for a later stall. Raises TimeoutError, which _download_verified
    retries like any other transport failure.
    """
    # read1, not read: HTTPResponse.read(n) loops until it has n bytes, so
    # at a trickle one call could outlast the whole window before the check
    # below ever ran. read1 returns whatever one socket read delivers.
    window_start = time.monotonic()
    window_bytes = 0
    while True:
        block = response.read1(_DOWNLOAD_CHUNK)
        if not block:
            return
        handle.write(block)
        window_bytes += len(block)
        elapsed = time.monotonic() - window_start
        if elapsed >= _PROGRESS_WINDOW:
            if window_bytes < _PROGRESS_FLOOR:
                raise TimeoutError(
                    f"{url} delivered only {window_bytes} bytes in the last "
                    f"{elapsed:.0f} s ({window_bytes / elapsed / 1024:.1f} "
                    f"KiB/s, floor {_PROGRESS_FLOOR / _PROGRESS_WINDOW / 1024:.0f} "
                    f"KiB/s); the server is trickling. Abandoning this "
                    f"attempt."
                )
            window_start = time.monotonic()
            window_bytes = 0


def _retry_after_seconds(error: urllib.error.HTTPError) -> float:
    """The server's Retry-After pause in seconds, capped; 0 when absent.

    Only the delta-seconds form is read. The HTTP-date form, or any value
    that is not a non-negative number, means "no request" and falls back to
    the plain backoff -- the header is advisory, and the backoff still waits.
    """
    headers = error.headers
    value = headers.get("Retry-After") if headers is not None else None
    if value is None:
        return 0.0
    try:
        seconds = float(value)
    except ValueError:
        return 0.0
    if not seconds >= 0.0:
        return 0.0
    return min(seconds, float(_RETRY_AFTER_CAP))


def _download_verified(
    meta: Mapping[str, object], filename: str, part: Path
) -> None:
    """Download `meta["url"]` onto `part`, verified, with retries.

    On return `part` exists and has the pinned size and md5. On failure it
    does not exist at all.

    Retried with backoff. Zenodo is a free academic host serving a 250 MB
    file, and it returns 5xx under load -- observed as
    `HTTPError: HTTP Error 504: Gateway Time-out` failing CI on pull
    requests that had touched nothing related. A transient gateway error
    should cost a few seconds, not a whole run.

    Only transport and integrity errors, 5xx, and Zenodo's rate-limit
    answers (403, 429: `_RETRYABLE_CLIENT_ERRORS`) are retried. A 404 means
    the URL or record is wrong, and retrying that just delays a real failure
    by _RETRY_BACKOFF seconds, so it is re-raised at once.
    """
    last_error: BaseException | None = None
    retry_after = 0.0
    for attempt in range(1, _DOWNLOAD_ATTEMPTS + 1):
        retry_after = 0.0
        try:
            _urlretrieve(str(meta["url"]), part)
            size = part.stat().st_size
            if size != meta["size"]:
                raise RuntimeError(
                    f"{filename} downloaded {size} bytes, expected "
                    f"{meta['size']}. The download was truncated; retry."
                )
            digest = _md5(part)
            if digest != meta["md5"]:
                raise RuntimeError(
                    f"{filename} has md5 {digest}, expected "
                    f"{meta['md5']}. The file on {_host(meta)} may have been "
                    f"replaced, or the download was corrupted."
                )
            return
        except urllib.error.HTTPError as e:
            if e.code < 500 and e.code not in _RETRYABLE_CLIENT_ERRORS:
                part.unlink(missing_ok=True)
                raise
            retry_after = _retry_after_seconds(e)
            last_error = e
        except (urllib.error.URLError, TimeoutError, RuntimeError) as e:
            last_error = e
        part.unlink(missing_ok=True)

        if attempt < _DOWNLOAD_ATTEMPTS:
            delay = max(_RETRY_BACKOFF * 2 ** (attempt - 1), retry_after)
            logger.warning(
                "Download of %s failed (attempt %d/%d): %s. Retrying in %ds.",
                filename,
                attempt,
                _DOWNLOAD_ATTEMPTS,
                last_error,
                delay,
            )
            time.sleep(delay)

    raise RuntimeError(
        f"Could not download {filename} from {_host(meta)} after "
        f"{_DOWNLOAD_ATTEMPTS} attempts: {last_error}"
    ) from last_error


def _fetch_via_cache(
    filename: str,
    meta: Mapping[str, object],
    dest: Path,
    on_fetch: Callable[[str], None] | None,
) -> bool:
    """Populate `dest` through the machine-level cache.

    Returns False if the cache could not serve or be populated, in which
    case the caller falls back to downloading straight to the destination
    (i.e. to the behaviour that predates the cache).
    """
    cache = _cache_dir()
    if cache is None:
        return False
    entry = _entry_path(cache, filename, meta)

    # Unlocked fast path: a warm cache costs one stat plus one md5.
    if entry.exists():
        if _entry_is_intact(entry, meta) and _link_into(entry, dest, meta):
            return True
        _discard_entry(entry)

    with _entry_lock(entry):
        # Re-check: whoever held the lock may have just fetched it for us.
        if entry.exists():
            if _entry_is_intact(entry, meta) and _link_into(entry, dest, meta):
                return True
            _discard_entry(entry)

        if on_fetch is not None:
            on_fetch(filename)
        logger.info(f"Downloading {filename} from {_host(meta)}...")

        fd, tmp_name = tempfile.mkstemp(
            dir=cache, prefix=Path(filename).name + ".", suffix=".part"
        )
        os.close(fd)
        part = Path(tmp_name)
        part.unlink()  # urlretrieve creates it; keep the name reserved only
        try:
            _download_verified(meta, filename, part)
            if not _publish(part, entry):
                # The download is good but the cache would not take it; use
                # it rather than throwing away a 250 MB transfer.
                return _link_into(part, dest, meta) or _move_into(part, dest)
        finally:
            with contextlib.suppress(OSError):
                part.unlink(missing_ok=True)

        return _link_into(entry, dest, meta)


def _move_into(source: Path, dest: Path) -> bool:
    """Last-ditch: move a verified download to the destination."""
    try:
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(source), str(dest))
        return True
    except OSError as e:  # pragma: no cover - both link and move failing
        logger.warning("Could not place %s: %s", dest, e)
        return False


def fetch_assets(
    assets: Mapping[str, Mapping[str, object]],
    dest_dir: Path | str,
    on_fetch: Callable[[str], None] | None = None,
) -> None:
    """Ensure every asset in `assets` is present and intact in `dest_dir`.

    Parameters
    ----------
    assets
        ``{filename: {"url": str, "size": int, "md5": str}}``. The size and
        md5 must come from the Zenodo record's own API
        (``https://zenodo.org/api/records/<id>``); they pin the content, so a
        re-uploaded or truncated file is caught rather than silently used.
        For a Zenodo asset, build it with ``zenodo_assets.assets(<record>)``
        rather than writing the pins out by hand.
    dest_dir
        Destination directory -- unchanged by the shared cache, which sits
        behind this function and only changes where the bytes come from.
        Created if a fetch is actually needed; a call that finds everything
        cached touches nothing.
    on_fetch
        Called with the filename immediately before each real download, and
        never when either cache is warm. Callers use it for one-time
        messages that only make sense when the asset is genuinely being
        fetched (see fetch_theoph's download notice). Keep it cheap and
        idempotent.

    Raises
    ------
    RuntimeError
        The attempt budget was exhausted (transport failures, truncation, or
        an md5 mismatch on every try). The message names the file and quotes
        the last error.
    urllib.error.HTTPError
        Re-raised immediately for any 4xx: a 404 means the URL or record is
        wrong, and retrying it just delays a real failure.
    """
    dest_dir = Path(dest_dir)
    for filename, meta in assets.items():
        dest = dest_dir / filename
        if dest.exists():
            actual = dest.stat().st_size
            if actual == meta["size"]:
                _adopt_destination(dest, filename, meta)
                continue
            logger.warning(
                "Cached %s is %d bytes, expected %d -- it is truncated or "
                "stale. Re-downloading.",
                dest,
                actual,
                meta["size"],
            )
            dest.unlink()

        if _fetch_via_cache(filename, meta, dest, on_fetch):
            logger.debug(f"Saved {filename} to {dest}")
            continue

        # No usable shared cache: download straight into the destination.
        # Serialized on a lock next to `dest`, with a re-check once it is
        # held, and staged under a per-process mkstemp name -- exactly as the
        # cache path does. With a fixed `<dest>.part` and no lock, two
        # processes fetching into one fresh tree (the test suite's xdist
        # workers, whose conftest switches the cache off) wrote the same
        # .part, and the first one's replace() pulled it out from under the
        # other's stat(): FileNotFoundError on NextGen.spectra.csv.part.
        dest_dir.mkdir(parents=True, exist_ok=True)
        with _entry_lock(dest):
            if dest.exists() and dest.stat().st_size == meta["size"]:
                # Whoever held the lock fetched it for us; it was verified
                # before the rename that made it visible.
                continue

            if on_fetch is not None:
                on_fetch(filename)
            logger.info(f"Downloading {filename} from {_host(meta)}...")

            fd, tmp_name = tempfile.mkstemp(
                dir=dest_dir, prefix=dest.name + ".", suffix=".part"
            )
            os.close(fd)
            part = Path(tmp_name)
            part.unlink()  # _urlretrieve creates it; keep the name reserved
            try:
                _download_verified(meta, filename, part)
                part.replace(dest)  # atomic within the same directory
            finally:
                part.unlink(missing_ok=True)

        logger.debug(f"Saved {filename} to {dest}")


def fetch_every_record() -> None:
    """Put every registered Zenodo record's files in their destinations.

    Driven by ``zenodo_assets.RECORDS``: each record is fetched by the
    module ``zenodo_assets.OWNERS`` names for it, through that module's
    own ``fetch_all()`` -- the loader's own destination and checks, never a
    second list of paths here.  A record listed in
    ``zenodo_assets.ON_DEMAND`` is SKIPPED (its owner is still checked):
    it is fetched only by its loader, when a fit actually needs it, or by
    calling the owner's ``fetch_all()`` by hand. Through the machine cache when it is on, so
    a warm machine (or a CI job that restored it) does this with no network
    access at all.

    The test suite runs this once before any test (tests/conftest.py), and
    CI runs it as its own step before the suite so the machine cache it
    saves holds every record whichever tests run. It is also the one-call
    pre-fetch for a machine that will run offline.

    Raises
    ------
    LookupError
        A registered record has no owner, or its owner has no
        ``fetch_all()``. A bookkeeping error in zenodo_assets.py, raised
        before anything is downloaded.
    RuntimeError
        One or more records could not be fetched (network, or a pin
        mismatch); every record is still attempted, and the message names
        each failure.
    """
    import importlib

    from . import zenodo_assets

    fetchers = []
    for name in sorted(zenodo_assets.RECORDS):
        if name not in zenodo_assets.OWNERS:
            raise LookupError(
                f"Zenodo record '{name}' has no owner in "
                f"zenodo_assets.OWNERS, so nothing can pre-fetch it; name "
                f"the module whose loader reads it."
            )
        owner = zenodo_assets.OWNERS[name]
        fetch_all = getattr(importlib.import_module(owner), "fetch_all", None)
        if not callable(fetch_all):
            raise LookupError(
                f"{owner}, the owner of Zenodo record '{name}', has no "
                f"fetch_all(); add one that fetches every file its loader "
                f"reads into the default destination."
            )
        if name in zenodo_assets.ON_DEMAND:
            continue
        fetchers.append((name, owner, fetch_all))
    stale = sorted(set(zenodo_assets.OWNERS) - set(zenodo_assets.RECORDS))
    if stale:
        raise LookupError(
            f"zenodo_assets.OWNERS names {stale}, which are not registered "
            f"records."
        )

    failures = []
    for name, owner, fetch_all in fetchers:
        try:
            fetch_all()
        except (RuntimeError, urllib.error.URLError, OSError) as e:
            failures.append(f"{name} ({owner}.fetch_all): {e}")
    if failures:
        raise RuntimeError(
            "Could not fetch every Zenodo record:\n  " + "\n  ".join(failures)
        )
