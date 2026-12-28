#!/usr/bin/env python3
"""mind-mem file locking — cross-platform advisory locks. Zero external deps.

Provides cooperative file locking for concurrent agent/session writes.
Uses a two-layer approach:
  1. threading.Lock for same-process (thread) contention
  2. O_CREAT|O_EXCL lockfile + OS-level locks for cross-process contention

Platform status — say only what is measured:

* **POSIX** — verified directly. Six processes, six hundred acquisitions
  each, zero overlaps; the crashed-holder hand-off measured over sixty
  rounds with six waiters.
* **Windows, breaking a crashed holder's lock** — verified only *by
  simulation* (a Linux run that refuses ``os.unlink`` for any path this
  process holds open, which is what a Windows runner does). No syscall in
  the break path removes or renames the lockfile any more: the winner
  adopts the abandoned file in place. See :meth:`FileLock._break_stale`.
* **Windows, release** — was a known open gap, inferred from documented
  Windows semantics; **measured** by CI run 33707752303 on every Windows
  row: three writers, ``LockTimeout (10.0s)`` from
  :meth:`FileLock._acquire_file_lock` after a handful of successful rounds,
  the holder alive, ``exit_codes=(1, 1, 1)``. The mechanism is the one the
  inference named. ``os.open``/``open`` never request ``FILE_SHARE_DELETE``,
  so :meth:`FileLock.release`'s post-close unlink is refused with
  ``ERROR_SHARING_VIOLATION`` while any *other* process has the lockfile
  open — a waiter inside :meth:`FileLock._stale_identity`'s read is enough
  — and :meth:`FileLock._unlink_if_ours` swallows the refusal, leaving a
  lockfile that names a live pid, which nothing breaks until that process
  exits. **Closed by construction**, not by retrying the unlink: the holder
  overwrites its pid with :data:`_RELEASED_SENTINEL` while it still holds
  the OS lock (so no breaker can be mid-adoption), then unlocks, closes and
  unlinks as before. A refused unlink now leaves a file every waiter reads
  as *confirmed free*, and the existing break arbitration — the OS lock,
  taken by exactly one — adopts it in place. On POSIX the unlink succeeds
  and the sentinel is never written (:data:`_UNLINK_MAY_BE_REFUSED` is a
  module constant; the OFF path is byte-identical to 5.0.1). Verified on
  Linux by simulation in ``tests/test_filelock.py``: ``os.unlink`` refused
  for the lockfile, the wedge reproduced with the sentinel off (positive
  control), the adoption with it on. Do not write "no wedge on Windows"
  until a Windows CI row is green; this note is the mechanism, the row is
  the measurement.

Usage:
    from filelock import FileLock

    with FileLock("path/to/file.md"):
        ...  # exclusive access to the file
    # Or manual:
    lock = FileLock("path/to/file.md", timeout=5.0)
    lock.acquire()
    try:
        ...
    finally:
        lock.release()
"""

from __future__ import annotations

import errno
import os
import sys
import threading
import time
from types import TracebackType

from . import lock_owner

#: errnos that mean "this filesystem does not implement advisory locking".
#: Not the same as "the lock is taken" (EWOULDBLOCK/EAGAIN), which must
#: never be swallowed. Some names are platform-specific, hence getattr.
_UNSUPPORTED_LOCK_ERRNOS: frozenset[int] = frozenset(
    code
    for code in (
        getattr(errno, "ENOLCK", None),
        getattr(errno, "EOPNOTSUPP", None),
        getattr(errno, "ENOTSUP", None),
        getattr(errno, "ENOSYS", None),
    )
    if code is not None
)

#: errnos that mean "another process holds this OS lock right now".
#:
#: The complement of :data:`_UNSUPPORTED_LOCK_ERRNOS`: that set is "this
#: filesystem cannot lock", this one is "it can, and somebody else has it".
#: Everything in NEITHER set is a hard failure -- EIO, ENOSPC, EBADF -- and
#: must keep propagating by name, because "the disk is failing" reported as
#: "lock timeout" names the wrong thing to whoever reads it.
#:
#: ``fcntl.flock(LOCK_NB)`` answers EWOULDBLOCK/EAGAIN. ``msvcrt.locking``
#: with ``LK_NBLCK`` answers EDEADLOCK, and EACCES on some CRT versions;
#: both are listed because the module cannot test the one it is not running
#: on. Platform-specific names go through getattr, as above.
_CONTENDED_LOCK_ERRNOS: frozenset[int] = frozenset(
    code
    for code in (
        getattr(errno, "EWOULDBLOCK", None),
        getattr(errno, "EAGAIN", None),
        getattr(errno, "EACCES", None),
        getattr(errno, "EDEADLK", None),
        getattr(errno, "EDEADLOCK", None),
    )
    if code is not None
)

#: Win32 error codes that mean "another process has this file open in a way
#: that forbids what we just asked for" -- contention, not a fault.
#:
#:   32  ERROR_SHARING_VIOLATION -- the file is open by someone else
#:   33  ERROR_LOCK_VIOLATION    -- a byte range someone else has locked
#:
#: Consulted only when CPython actually supplies ``winerror``, which it does
#: for the calls it makes through Win32 directly and does NOT for the ones it
#: makes through the CRT. ``os.open`` is a CRT call (``_wopen``): the failure
#: measured on the runners rendered as ``[Errno 13] Permission denied``, and
#: an ``OSError`` carrying a ``winerror`` renders ``[WinError 32] ...`` --
#: so on that path ``winerror`` was NULL and only ``errno`` was set. Hence
#: this set is a supplement to the errno test below, never a replacement for
#: it: matching on ``winerror`` alone would have caught nothing.
_SHARING_VIOLATION_WINERRORS: frozenset[int] = frozenset({32, 33})


def _is_lock_contention(exc: OSError) -> bool:
    """Whether *exc* means "somebody else has it", not "this is broken".

    The single definition of contention for every arm in this module, so a
    new call site cannot invent its own answer. Hard failures -- EIO,
    ENOSPC, EBADF -- are in neither vocabulary and keep propagating by name,
    because a failing disk reported as a lock timeout names the wrong thing.
    """
    winerror = getattr(exc, "winerror", None)
    if winerror is not None and winerror in _SHARING_VIOLATION_WINERRORS:
        return True
    return exc.errno in _CONTENDED_LOCK_ERRNOS


#: Byte offset of the one-byte region every OS lock in this module takes.
#:
#: ``msvcrt.locking`` locks *from the current file position*. A holder locks
#: straight after writing its pid, so it would lock at offset ``len(pid)+1``
#: (``+2`` in the text mode ``os.open`` gives you on Windows); a breaker
#: opens a fresh descriptor and would lock at 0. Non-overlapping regions do
#: not contend, so without this seek the arbitration in
#: :meth:`FileLock._break_stale` is real breaker-vs-breaker and **vacuous**
#: breaker-vs-live-holder on Windows — the "a live process holds it after
#: all" branch could never fire for a real holder.
#:
#: The offset is far past any pid rather than 0 on purpose. Windows byte
#: locks are mandatory, so a lock over the bytes a reader's buffered
#: ``read()`` asks for would make every waiter's
#: :meth:`FileLock._stale_identity` raise ``PermissionError``. Locking past
#: end-of-file is permitted and touches nothing anyone reads.
#:
#: ``fcntl.flock`` is whole-file and position-independent, so the seek is
#: only made on the ``msvcrt`` branches — an OFF-platform cost of zero.
_LOCK_REGION_OFFSET = 1 << 20

#: What a break attempt did, and therefore what the acquirer does next.
#: Three answers, not two: "I now hold it", "the corpse is gone, retry the
#: create at once", and "somebody else owns it, go back to the poll".
_BREAK_ADOPTED = "adopted"
_BREAK_REMOVED = "removed"
_BREAK_NOTHING = "nothing"

#: Whether :meth:`FileLock.release`'s unlink can be refused by another
#: process merely reading the lockfile. True on Windows (no
#: ``FILE_SHARE_DELETE`` on any handle CPython opens); on POSIX a name can
#: always be removed, so the release path below stays exactly what it was.
#: A module constant rather than a per-call probe so the OFF path costs one
#: attribute read, and so a Linux test can flip it to run the Windows path.
_UNLINK_MAY_BE_REFUSED: bool = sys.platform == "win32"

#: What a releasing holder writes over its pid when its unlink might be
#: refused. Read by :meth:`FileLock._stale_identity` as "the owner finished
#: and said so": confirmed free, not merely unknown, so a waiter may break
#: it at once instead of waiting for the owner's pid to die. It is written
#: while the OS lock is still held, so a reader can never see it beside an
#: adoption in progress.
_RELEASED_SENTINEL = "released"


def _seek_lock_region(fd: int) -> None:
    """Position *fd* on the one region every ``msvcrt`` lock contends for."""
    os.lseek(fd, _LOCK_REGION_OFFSET, os.SEEK_SET)


class LockTimeout(Exception):
    """Raised when lock acquisition times out."""


class FileLock:
    """Cross-platform advisory file lock.

    Creates a .lock file next to the target. Uses OS-level locking
    where available, falls back to atomic create for portability.
    Includes threading.Lock for intra-process mutual exclusion.

    Parameters:
        path: Path to the file to lock.
        timeout: Max seconds to wait for lock (0 = non-blocking, -1 = infinite).
        poll_interval: Seconds between retry attempts.
    """

    # Class-level thread locks keyed by lock_path for intra-process safety
    _thread_locks: dict = {}
    _thread_lock_guard = threading.Lock()

    def __init__(self, path: str, timeout: float = 10.0, poll_interval: float = 0.05) -> None:
        self.path = os.path.abspath(path)
        self.lock_path = self.path + ".lock"
        self.timeout = timeout
        self.poll_interval = poll_interval
        self._lock_fd: int | None = None
        #: (st_dev, st_ino) of the lockfile this instance created, set once
        #: the acquire succeeds. Only the process holding *this* inode may
        #: remove it: a lockfile is a claim, and unlinking one by path alone
        #: is how a releasing process deletes its successor's claim and puts
        #: two writers inside the same critical section.
        self._lock_identity: tuple[int, int] | None = None
        self._unproven: tuple[int, int] | None = None  # the lockfile whose owner may still run, for all that Windows says
        self._owns_thread_lock = False

    def acquire(self) -> None:
        """Acquire the lock. Raises LockTimeout if timeout exceeded."""
        # Layer 1: Acquire intra-process thread lock
        with self._thread_lock_guard:
            if self.lock_path not in self._thread_locks:
                self._thread_locks[self.lock_path] = threading.Lock()
            tlock = self._thread_locks[self.lock_path]

        start = time.monotonic()
        remaining = self.timeout

        if self.timeout == 0:
            if not tlock.acquire(blocking=False):
                raise LockTimeout(f"Could not acquire lock: {lock_owner.named(self.lock_path)}")
        elif self.timeout < 0:
            tlock.acquire()
        else:
            if not tlock.acquire(timeout=remaining):
                raise LockTimeout(f"Lock timeout ({self.timeout}s) for: {lock_owner.named(self.lock_path)}")
        self._owns_thread_lock = True

        # Layer 2: Acquire cross-process file lock. BaseException, not
        # Exception: a KeyboardInterrupt landing inside the acquire poll
        # loop must still hand back the thread lock, or this lock_path is
        # dead for every other thread in the process.
        try:
            self._acquire_file_lock(start)
        except BaseException:
            self._owns_thread_lock = False
            tlock.release()
            raise

    def _acquire_file_lock(self, start: float) -> None:
        """Acquire the filesystem-level lock."""
        while True:
            fd = self._try_create_claim()
            if fd is None:
                abandoned = self._stale_identity()
                if abandoned is not None:
                    outcome = self._break_stale(abandoned)
                    if outcome == _BREAK_ADOPTED:
                        # We won the arbitration and took the abandoned file
                        # over in place. "Exactly one breaker" and "exactly
                        # one holder afterwards" are the same event now, so
                        # there is no create to race back into.
                        return
                    if outcome == _BREAK_REMOVED:
                        # Verified gone, not merely asked-to-go: this is the
                        # one path that loops without sleeping or checking
                        # the deadline, so _break_stale only reports it
                        # once the corpse is confirmed off the path.
                        continue

                if self.timeout == 0:
                    raise LockTimeout(f"Could not acquire lock: {lock_owner.named(self.lock_path)}")
                elapsed = time.monotonic() - start
                if self.timeout > 0 and elapsed >= self.timeout:
                    raise LockTimeout(f"Lock timeout ({self.timeout}s) for: {lock_owner.named(self.lock_path)}")
                time.sleep(self.poll_interval)
                continue

            # The lockfile now exists on disk and names THIS live pid, so it
            # can never be judged stale by another acquirer. Anything that
            # fails from here on must undo it, or the lock is wedged for the
            # lifetime of this process — every later acquire would find a
            # live-pid lockfile and block to LockTimeout.
            try:
                os.write(fd, lock_owner.claim())
            except BaseException:
                self._discard_lock_file(fd)
                raise
            try:
                self._os_lock(fd)
            except OSError as exc:
                if not _is_lock_contention(exc):
                    # A HARD failure -- EIO, ENOSPC, EBADF. Not contention,
                    # and not something waiting can fix. It keeps the
                    # behaviour it always had: undo the claim (so no
                    # live-pid lockfile survives to wedge the path) and
                    # propagate by name, because an I/O error reported as a
                    # lock timeout names the wrong thing.
                    self._discard_lock_file(fd)
                    raise
                # LOST THE ARBITRATION, not a failure. ``acquire`` promises
                # the lock or ``LockTimeout``; a caller writing
                # ``with FileLock(p, timeout=30):`` has nothing it can do
                # with a bare ``OSError``, and gets none of the retry the
                # ``FileExistsError`` arm above performs for the very same
                # situation one syscall earlier. So this is the same answer,
                # reached one step later: undo the claim and go back to the
                # poll with the deadline still running.
                #
                # The situation: we created this lockfile with ``O_EXCL``, so
                # nothing else should be able to hold its OS lock — and on
                # POSIX nothing can, which is why this arm is unreachable
                # there and the module behaved for years as though it did not
                # need to exist. It is reachable where a filesystem hands a
                # breaker the SAME ``(st_dev, st_ino)`` for a brand-new file
                # as for the corpse it judged: NTFS reuses a freed MFT record
                # immediately, so a ``_break_stale`` racing our create passes
                # its identity check against OUR file and adopts it in the
                # window between our ``os.open`` and this lock. ``_break_stale``
                # holds the OS lock across that adoption on purpose — it is
                # "the only thing here that is atomic" — so the arbitration is
                # already correct and exactly one process is inside the
                # section. Only the loser's behaviour was wrong: it raised.
                #
                # Measured against the shipped code, injecting the EWOULDBLOCK
                # this arm now catches: ``FileLock.acquire`` propagated
                # ``BlockingIOError`` straight through the ``with`` statement.
                # Two Windows CI suites lost workers to that, reporting only
                # ``a worker failed: (0, 0, 1, 1, 0, 1)``.
                #
                # ``_discard_lock_file`` is unchanged and is what the raising
                # path already did before re-raising, so this adds no unlink
                # that was not already attempted — and on the platform where
                # an adopter can be holding this file, that unlink is refused
                # for want of ``FILE_SHARE_DELETE`` and the adopter keeps its
                # claim. ``ENOSPC``/``EIO`` from the ``os.write`` above still
                # propagate by name; only the lock attempt polls.
                self._discard_lock_file(fd)
                if self.timeout == 0:
                    raise LockTimeout(f"Could not acquire lock: {lock_owner.named(self.lock_path)}") from None
                elapsed = time.monotonic() - start
                if self.timeout > 0 and elapsed >= self.timeout:
                    raise LockTimeout(f"Lock timeout ({self.timeout}s) for: {lock_owner.named(self.lock_path)}") from None
                time.sleep(self.poll_interval)
                continue
            except BaseException:
                self._discard_lock_file(fd)
                raise
            try:
                st = os.fstat(fd)
                self._lock_identity = (st.st_dev, st.st_ino)
            except OSError:
                self._lock_identity = None
            self._lock_fd = fd
            return

    def _try_create_claim(self) -> int | None:
        """Create the lockfile and return its fd, or ``None`` if it is held.

        Raises for anything that is not contention, so a real fault still
        reaches the caller by name.

        POSIX says "held" with ``FileExistsError`` and nothing else, which is
        why this arm caught only that for as long as the module existed.
        Windows has a second answer. Measured on windows-latest 3.12 (CI run
        33904519141, job 101126178298), six processes contending for one
        lock: four died with ``PermissionError: [Errno 13] Permission
        denied: 'C:\\...\\shared_fixed.dat.lock'`` raised straight out of
        ``acquire``, and the same error killed a worker in the served-ledger
        gate. Zero mutual-exclusion violations were ever reported -- the lock
        was correct throughout. Only the LOSER of the race was wrong: it
        raised where the ``FileExistsError`` answer would have waited.

        ``EACCES`` on a create is ambiguous in a way ``EEXIST`` is not: it is
        also what a directory nobody may write to answers. The lockfile
        EXISTING is what disambiguates -- refused because it is already there
        is contention; refused with nothing there at all is a permissions
        fault.

        Hence the second attempt, and it is not belt-and-braces. The
        existence check races the holder's release: a lockfile can be gone by
        the time we stat it, and reading that as a fault would crash a caller
        for winning a race. One retry resolves it without guessing -- if the
        file really did vanish the create now SUCCEEDS, and if it is still
        refused with still nothing there, nothing was ever there to hold and
        the error is real. Bounded at two attempts so a genuinely
        unwritable directory cannot spin.
        """
        for last_attempt in (False, True):
            try:
                return os.open(self.lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
            except FileExistsError:
                return None
            except OSError as exc:
                if not _is_lock_contention(exc):
                    raise
                if os.path.exists(self.lock_path):
                    return None  # somebody has it: poll, do not raise
                if last_attempt:
                    raise  # refused, and nothing is there to refuse it FOR
        raise AssertionError("unreachable")  # pragma: no cover

    def _discard_lock_file(self, fd: int) -> None:
        """Close ``fd`` and remove the lockfile, ignoring cleanup errors.

        Used on the failure path of :meth:`_acquire_file_lock`, where the
        original error is about to be re-raised and must not be masked.
        """
        self._lock_fd = None
        self._lock_identity = None
        # Identify the lockfile we created BEFORE closing it, so the unlink
        # below removes our own claim and never a successor's.
        try:
            st = os.fstat(fd)
            identity: tuple[int, int] | None = (st.st_dev, st.st_ino)
        except OSError:
            identity = None
        try:
            os.close(fd)
        except OSError:
            pass
        self._unlink_if_ours(identity)

    def release(self) -> None:
        """Release the lock, removing only the lockfile this instance owns.

        The unlink is conditional on identity, not on the path existing.
        Unlinking by path removes whatever lockfile happens to be there
        *now*, which after any hand-off is the next holder's claim — and a
        claim deleted out from under its owner lets the following acquirer
        create a second one, so two processes run the same critical section
        believing they are alone. A second ``release()`` call, or a release
        by an instance that never acquired, therefore removes nothing.
        """
        fd, identity = self._lock_fd, self._lock_identity
        self._lock_fd = None
        self._lock_identity = None
        if fd is not None:
            if _UNLINK_MAY_BE_REFUSED:
                self._mark_released(fd)
            try:
                self._os_unlock(fd)
            except OSError:
                pass
            finally:
                # close() runs even if the unlock failed — otherwise a
                # filesystem that errors on LOCK_UN leaks a descriptor per
                # release for the lifetime of the process.
                try:
                    os.close(fd)
                except OSError:
                    pass
            self._unlink_if_ours(identity)

        # Release thread lock
        if self._owns_thread_lock:
            self._owns_thread_lock = False
            with self._thread_lock_guard:
                tlock = self._thread_locks.get(self.lock_path)
            if tlock is not None:
                try:
                    tlock.release()
                except RuntimeError:
                    pass

    #: Seconds a lockfile whose contents cannot be read as a pid must sit
    #: untouched before it is treated as abandoned. Long enough that it can
    #: only mean a crash, never a writer mid-handshake.
    _UNREADABLE_LOCK_GRACE_SECONDS = 300

    @staticmethod
    def _mark_released(fd: int) -> None:
        """Overwrite the pid with :data:`_RELEASED_SENTINEL` before the unlink is attempted.

        Called with the OS lock still held, so the file cannot be mid-adoption
        by a breaker while the sentinel lands. If the unlink that follows is
        refused (a waiter had the file open), the file left behind says
        "released" instead of naming a live pid, and the next
        :meth:`_stale_identity` breaks it through the same arbitration a
        crashed holder's file goes through. Best effort: a failure here leaves
        exactly the file the unlink-only release left, no worse.
        """
        try:
            os.ftruncate(fd, 0)
            os.lseek(fd, 0, os.SEEK_SET)
            os.write(fd, _RELEASED_SENTINEL.encode())
        except OSError:
            pass

    def _unlink_if_ours(self, identity: tuple[int, int] | None) -> None:
        """Remove the lockfile only while it is still the one in *identity*.

        Every caller closes its own descriptor first, so this is legal on
        Windows as far as *this* process is concerned. It is not legal as
        far as every other process is concerned: a waiter with the lockfile
        open inside :meth:`_stale_identity`'s read is enough to make the
        unlink fail with ``ERROR_SHARING_VIOLATION`` (measured; see the
        module docstring), and the ``except OSError: pass`` below swallows
        it. That is safe only because :meth:`release` wrote
        :data:`_RELEASED_SENTINEL` over the pid first on such platforms, so
        the file left behind is one every waiter may break.
        """
        if identity is None:
            return
        try:
            st = os.stat(self.lock_path)
        except OSError:
            return  # already gone, or not ours to look at
        if (st.st_dev, st.st_ino) != identity:
            return  # somebody else's claim now — leave it alone
        try:
            os.unlink(self.lock_path)
        except OSError:
            pass

    def _stale_identity(self) -> tuple[int, int] | None:
        """Identify the lockfile only if its owner is *confirmed* gone.

        Returns ``(st_dev, st_ino)`` of a lockfile that may be broken, or
        ``None`` to wait. ``None`` is the answer for every state that is
        merely unknown, and that distinction is the whole point:

        * **empty** — a lockfile is created and then written, so an empty
          one is a live acquirer caught between the two syscalls, not a
          corpse. Reading it as stale let a second process break a lock
          that was being taken and walk straight into the critical section.
        * **missing** — the holder released between our failed create and
          this read. There is nothing to break; the next create attempt
          will simply win.
        * **unreadable / not a pid** — junk on disk is not evidence the
          owner died. Only after :attr:`_UNREADABLE_LOCK_GRACE_SECONDS` of
          no change does it become a corpse rather than a mystery.

        A living pid with another start time is a dead owner too (:mod:`mind_mem.lock_owner`).

        Measured before this distinction existed: six processes taking the
        same lock 400 times each recorded **155 mutual-exclusion
        violations** — two holders inside the section at once.
        """
        try:
            st = os.stat(self.lock_path)
            with open(self.lock_path, "r", encoding="utf-8") as f:
                pid_str = f.read().strip()
        except OSError:
            return None  # vanished or unreadable right now: wait, do not break
        identity = (st.st_dev, st.st_ino)

        if not pid_str:
            # Being written right now, or a crash between create and write.
            # Only the clock can tell the two apart.
            return identity if self._older_than_grace(st) else None

        if pid_str == _RELEASED_SENTINEL:
            # The owner finished, said so, and its unlink was refused (see
            # ``_mark_released``). Confirmed free, not unknown: no grace, no
            # pid probe. ``_break_stale`` still arbitrates WHO takes it.
            return identity

        try:
            pid, started = lock_owner.read_claim(pid_str)
        except ValueError:
            return identity if self._older_than_grace(st) else None

        if sys.platform == "win32":
            running = self._pid_exists_win(pid)
            self._unproven = identity if running is None else None
            return None if running else identity
        try:
            os.kill(pid, 0)
            return identity if lock_owner.is_another(pid, started) else None  # alive: the owner, or a later process with its number
        except ProcessLookupError:
            return identity  # confirmed dead owner
        except PermissionError:  # alive, just not ours to signal
            return identity if lock_owner.is_another(pid, started) else None

    def _corpse_is_gone(self, identity: tuple[int, int]) -> bool:
        """Whether the lockfile in *identity* is really no longer at the path.

        :data:`_BREAK_REMOVED` sends the acquirer straight back into the
        create with no sleep and no timeout check, so it has to be a
        verified fact rather than a hope. ``_unlink_if_ours`` swallows a
        refused unlink — a Windows sharing violation, a read-only
        directory, an immutable bit — and reporting "removed" on the
        strength of having *asked* is how an acquirer ends up in a loop
        that never consults its own deadline. Measured before this check
        existed, with the pre-adoption break under simulated Windows unlink
        semantics: a worker still burning 98% of a core fourteen minutes
        later, never having reached its 30-second timeout.
        """
        try:
            st = os.stat(self.lock_path)
        except OSError:
            return True  # gone
        return (st.st_dev, st.st_ino) != identity  # somebody else's claim now

    def _older_than_grace(self, st: os.stat_result) -> bool:
        """True when *st* has been untouched past the abandonment grace."""
        return (time.time() - st.st_mtime) > self._UNREADABLE_LOCK_GRACE_SECONDS

    def _is_stale(self) -> bool:
        """Whether the existing lockfile is from a process that is gone."""
        return self._stale_identity() is not None

    def _break_stale(self, identity: tuple[int, int] | None = None) -> str:
        """Take an abandoned lock from its dead owner — by *adopting* it.

        Returns one of :data:`_BREAK_ADOPTED` (this instance now holds the
        lock: ``_lock_fd`` and ``_lock_identity`` are set and the OS lock is
        held), :data:`_BREAK_REMOVED` (no OS locking on this filesystem, the
        corpse was unlinked, retry the create) or :data:`_BREAK_NOTHING`.

        *identity* is the lockfile :meth:`_stale_identity` judged. Checking
        it before acting is necessary and, on its own, not sufficient:
        ``stat`` then ``unlink`` is two syscalls, so two waiters can both
        confirm the dead file, the first can unlink it and create its own
        live claim, and the second's unlink — still aimed at the path —
        removes that claim. Both then create a lockfile and both believe
        they hold the lock. Measured with the identity check alone: four
        overlaps in 4320 acquisitions, down from ~3% but not gone.

        So the break is arbitrated by the OS lock, which is the only thing
        here that is atomic. A breaker must first take the OS lock on the
        abandoned file; the dead owner's is released by the kernel, so it
        succeeds for exactly one waiter, and while it is held nobody else
        can break that inode. Holder and breaker contend for the *same*
        region on every platform — see :data:`_LOCK_REGION_OFFSET`, without
        which the Windows arbitration would be vacuous against a live
        holder.

        **Nothing is unlinked during a break.** The winner truncates the
        abandoned file, writes its own pid into it, and keeps the
        descriptor and the OS lock: it does not hand the file back to the
        ``O_EXCL`` race it just won. That is what makes this legal on
        Windows, where a file cannot be unlinked while a descriptor is open
        on it without ``FILE_SHARE_DELETE`` — which CPython never requests,
        so the old unlink-under-our-own-fd could never succeed there and
        every waiter spun to its timeout. It is also *stronger* than the
        unlink: "exactly one breaker" and "exactly one holder afterwards"
        used to be two events, and are now one.

        Losers of the arbitration return to the poll. The one window worth
        naming — a loser that read the dead pid before the adopter's
        rewrite landed — is closed by the same two steps it always was: the
        identity check says "the inode I judged", and the lock attempt then
        fails because the adopter holds it. The rewrite is not atomic, but
        it does not need to be: the adopter holds the OS lock across it, so
        every state a reader can catch it in (empty, or a truncated pid) is
        one :meth:`_stale_identity` answers with "wait", and any waiter that
        does judge it stale is refused here.

        A filesystem with no OS locking has nothing to arbitrate with and
        degrades to the identity-checked unlink — the same portability
        fallback :meth:`_os_lock` documents, and no worse than before. That
        branch closes the descriptor *before* unlinking, so it is legal on
        Windows too; NTFS never reaches it. It reports
        :data:`_BREAK_REMOVED` only once :meth:`_corpse_is_gone` confirms
        the unlink actually happened, because that answer sends the
        acquirer back into the create with no sleep and no deadline check.
        """
        if identity is None:
            identity = self._stale_identity()
        if identity is None:
            return _BREAK_NOTHING
        try:
            fd = os.open(self.lock_path, os.O_RDWR)
        except OSError:  # vanished: nothing to break
            return _BREAK_NOTHING
        adopted = False
        try:
            # Identity BEFORE the lock, never after: between judging the
            # file and opening it, its owner may have unlinked it and an
            # acquirer created a fresh one at the same path. Locking that
            # stranger's inode — even for the moment it takes to notice —
            # makes its creator's own OS lock fail EWOULDBLOCK and its
            # perfectly ordinary acquire raise.
            st = os.fstat(fd)
            if (st.st_dev, st.st_ino) != identity:
                return _BREAK_NOTHING  # not the file we judged
            held = self._try_os_lock(fd)
            if held is None:
                # No OS locking here, so nothing can arbitrate. Close first:
                # the unlink below is the one this module is not allowed to
                # issue while it holds a descriptor on the file.
                os.close(fd)
                fd = -1
                if identity == self._unproven:
                    return _BREAK_NOTHING  # nobody proved that the owner ended
                self._unlink_if_ours(identity)
                return _BREAK_REMOVED if self._corpse_is_gone(identity) else _BREAK_NOTHING
            if not held:
                return _BREAK_NOTHING  # a live process holds it after all
            try:
                on_path = os.stat(self.lock_path)
            except OSError:
                return _BREAK_NOTHING  # already unlinked by its owner
            if (on_path.st_dev, on_path.st_ino) != identity:
                return _BREAK_NOTHING  # the path names somebody else's claim
            # Adopt. From here the file is ours: same inode, our pid, our
            # descriptor, our OS lock. release() unwinds it like any other.
            try:
                os.ftruncate(fd, 0)
                os.lseek(fd, 0, os.SEEK_SET)
                os.write(fd, lock_owner.claim())
            except OSError as exc:
                if not _is_lock_contention(exc):
                    raise
                # The rewrite that MAKES the adoption could not land, so no
                # adoption happened: report the break as not taken and let
                # the acquire poll on with its deadline still running. The
                # ``finally`` below releases the OS lock and closes the
                # descriptor, and nothing was unlinked, so the corpse is
                # left exactly as it was for the next waiter to try.
                #
                # Reachable on Windows for the same reason the create arm is:
                # ``ftruncate`` is ``_chsize_s`` and ``write`` is ``_write``,
                # both CRT calls that answer EACCES where the platform means
                # ERROR_SHARING_VIOLATION / ERROR_LOCK_VIOLATION. Truncating a
                # file whose byte range someone still has locked is precisely
                # the second of those. A hard error here -- EIO, ENOSPC --
                # still propagates: an adoption that failed because the disk
                # failed must not be reported as a lost race.
                return _BREAK_NOTHING
            self._lock_identity = identity
            self._lock_fd = fd
            adopted = True
            return _BREAK_ADOPTED
        finally:
            if not adopted and fd >= 0:
                try:
                    self._os_unlock(fd)
                except OSError:
                    pass
                try:
                    os.close(fd)
                except OSError:
                    pass

    def _try_os_lock(self, fd: int) -> bool | None:
        """Take the OS lock without waiting.

        ``True`` when this process now holds it, ``False`` when another
        live process does, and ``None`` when the filesystem does not
        implement advisory locking at all — the three answers
        :meth:`_break_stale` has to tell apart, where :meth:`_os_lock`
        raises for the second and silently succeeds for the third.
        """
        try:
            try:
                import fcntl
            except ImportError:
                try:
                    import msvcrt
                except ImportError:
                    return None
                _seek_lock_region(fd)
                msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)  # type: ignore[attr-defined]
            else:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            if exc.errno in _UNSUPPORTED_LOCK_ERRNOS:
                return None
            if _is_lock_contention(exc):
                return False
            raise
        return True

    @staticmethod
    def _pid_exists_win(pid: int) -> bool | None:
        """Whether *pid* still runs on Windows. An exited process opens too while anybody holds a handle to it.

        ``None`` when Windows does not say: the number can belong to a service that started later. Then the OS lock of the
        file decides, which a living owner holds.
        """
        try:
            import ctypes

            kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)  # type: ignore[attr-defined]
            handle = kernel32.OpenProcess(0x100000, False, pid)  # SYNCHRONIZE
            if not handle:
                # ERROR_INVALID_PARAMETER means no such PID. Access denial proves nothing.
                return False if ctypes.get_last_error() == 87 else None  # type: ignore[attr-defined]
            try:
                return bool(kernel32.WaitForSingleObject(handle, 0) != 0)  # only WAIT_OBJECT_0 proves exit
            finally:
                kernel32.CloseHandle(handle)
        except (OSError, ImportError, AttributeError):
            return None

    def _os_lock(self, fd: int) -> None:
        """Apply OS-level exclusive lock if available.

        OS-level locking is an *upgrade* on top of the O_CREAT|O_EXCL
        lockfile, not the primary mechanism. A filesystem that does not
        implement it (some NFS/FUSE/network mounts return ENOLCK,
        EOPNOTSUPP or ENOSYS) therefore degrades to lockfile-only
        exclusion rather than failing the acquire — the portability
        fallback this module documents. Every other error, including the
        EWOULDBLOCK that means another process really does hold the lock,
        propagates to the caller.
        """
        try:
            import fcntl

            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError as e:
                if e.errno not in _UNSUPPORTED_LOCK_ERRNOS:
                    raise
        except ImportError:
            try:
                import msvcrt

                try:
                    _seek_lock_region(fd)
                    msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)  # type: ignore[attr-defined]
                except OSError as e:
                    if e.errno not in _UNSUPPORTED_LOCK_ERRNOS:
                        raise
            except ImportError:
                pass

    def _os_unlock(self, fd: int) -> None:
        """Release OS-level lock.

        The seek matters here as much as it does on the way in: unlocking a
        region nobody locked is an error on Windows, and leaves the region
        that *was* locked held for the life of the descriptor.
        """
        try:
            import fcntl

            fcntl.flock(fd, fcntl.LOCK_UN)
        except ImportError:
            try:
                import msvcrt

                _seek_lock_region(fd)
                msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)  # type: ignore[attr-defined]
            except ImportError:
                pass

    def __enter__(self) -> FileLock:
        self.acquire()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        self.release()

    def __repr__(self) -> str:
        return f"FileLock({self.path!r})"


# Aliases for compatibility with huggingface_hub and other packages
# that import BaseFileLock / SoftFileLock from filelock.
BaseFileLock = FileLock
SoftFileLock = FileLock
