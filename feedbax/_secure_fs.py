"""Strict descriptor-relative filesystem authority.

This import-leaf module owns the security invariants shared by custody,
analysis, training, and orchestration.  Callers keep their domain-specific
error types and operation rules, but cannot weaken path traversal silently.
"""

from __future__ import annotations

import ctypes
import errno
import os
import stat
import sys
import threading
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from enum import Enum
from pathlib import Path
from typing import TypeAlias


ErrorFactory: TypeAlias = Callable[[str], Exception]
DirectoryRecord: TypeAlias = tuple[Path, int, os.stat_result]
_DIR_FD_SUPPORT = frozenset(operation.__name__ for operation in os.supports_dir_fd)
_FOLLOW_SYMLINK_SUPPORT = frozenset(operation.__name__ for operation in os.supports_follow_symlinks)


def rename_no_replace(
    source_name: str,
    destination_name: str,
    *,
    source_dir_fd: int,
    destination_dir_fd: int,
    error_factory: ErrorFactory,
    context: str,
) -> None:
    """Atomically rename one descriptor-relative entry without replacement."""
    _rename_atomic(
        source_name,
        destination_name,
        source_dir_fd=source_dir_fd,
        destination_dir_fd=destination_dir_fd,
        error_factory=error_factory,
        context=context,
        exchange=False,
    )


def rename_exchange(
    source_name: str,
    destination_name: str,
    *,
    source_dir_fd: int,
    destination_dir_fd: int,
    error_factory: ErrorFactory,
    context: str,
) -> None:
    """Atomically exchange two existing entries, including nonempty directories."""
    _rename_atomic(
        source_name,
        destination_name,
        source_dir_fd=source_dir_fd,
        destination_dir_fd=destination_dir_fd,
        error_factory=error_factory,
        context=context,
        exchange=True,
    )


def _rename_atomic(
    source_name: str,
    destination_name: str,
    *,
    source_dir_fd: int,
    destination_dir_fd: int,
    error_factory: ErrorFactory,
    context: str,
    exchange: bool,
) -> None:
    libc = ctypes.CDLL(None, use_errno=True)
    source_bytes = os.fsencode(source_name)
    destination_bytes = os.fsencode(destination_name)
    if hasattr(libc, "renameatx_np"):
        result = libc.renameatx_np(
            source_dir_fd,
            source_bytes,
            destination_dir_fd,
            destination_bytes,
            0x00000002 if exchange else 0x00000004,
        )
    elif hasattr(libc, "renameat2"):
        result = libc.renameat2(
            source_dir_fd,
            source_bytes,
            destination_dir_fd,
            destination_bytes,
            2 if exchange else 1,
        )
    else:
        raise error_factory(f"{context} requires atomic rename support")
    if result == 0:
        return
    error = ctypes.get_errno()
    if error == errno.EEXIST:
        raise FileExistsError(f"{context} destination already exists: {destination_name}")
    raise error_factory(f"{context} failed: {os.strerror(error)}")


class SecurePathRigor(Enum):
    """The object guarantee required from a descriptor-relative open."""

    DIRECTORY_IDENTITY = "directory-identity"
    REGULAR_FILE_IDENTITY = "regular-file-identity"
    SINGLE_LINK_FILE_IDENTITY = "single-link-file-identity"


def canonicalize_trusted_system_aliases(path: Path | str) -> Path:
    """Canonicalize only Darwin's fixed first-level ``/tmp`` and ``/var`` aliases."""
    absolute_path = Path(os.path.abspath(path))
    if sys.platform != "darwin" or len(absolute_path.parts) < 2:
        return absolute_path
    alias_name = absolute_path.parts[1]
    expected = {
        "tmp": (Path("/private/tmp"), {"private/tmp", "/private/tmp"}),
        "var": (Path("/private/var"), {"private/var", "/private/var"}),
    }.get(alias_name)
    if expected is None:
        return absolute_path
    canonical_prefix, allowed_targets = expected
    alias_path = Path(absolute_path.anchor) / alias_name
    try:
        alias_stat = alias_path.lstat()
        alias_target = os.readlink(alias_path)
    except OSError:
        return absolute_path
    if not stat.S_ISLNK(alias_stat.st_mode) or alias_target not in allowed_targets:
        return absolute_path
    return canonical_prefix.joinpath(*absolute_path.parts[2:])


def require_secure_path_capabilities(
    rigor: SecurePathRigor,
    *,
    error_factory: ErrorFactory,
    extra_dir_fd_operations: Iterable[Callable[..., object]] = (),
    require_link_no_follow: bool = False,
) -> None:
    """Fail closed unless the runtime can enforce ``rigor``."""
    required_constants = {"O_NOFOLLOW"}
    if rigor is SecurePathRigor.DIRECTORY_IDENTITY:
        required_constants.add("O_DIRECTORY")
    else:
        required_constants.add("O_NONBLOCK")
    missing = [name for name in required_constants if not getattr(os, name, 0)]

    required_operation_names = ("open", "stat", *(op.__name__ for op in extra_dir_fd_operations))
    missing.extend(name for name in required_operation_names if name not in _DIR_FD_SUPPORT)
    if "stat" not in _FOLLOW_SYMLINK_SUPPORT:
        missing.append("stat(follow_symlinks=False)")
    if require_link_no_follow and "link" not in _FOLLOW_SYMLINK_SUPPORT:
        missing.append("link(follow_symlinks=False)")
    if missing:
        raise error_factory(
            "secure filesystem operations require descriptor-relative no-follow support; "
            "unavailable: " + ", ".join(sorted(set(missing)))
        )


def directory_open_flags(*, error_factory: ErrorFactory) -> int:
    require_secure_path_capabilities(
        SecurePathRigor.DIRECTORY_IDENTITY,
        error_factory=error_factory,
    )
    return os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | getattr(os, "O_CLOEXEC", 0)


def file_open_flags(
    *,
    rigor: SecurePathRigor,
    error_factory: ErrorFactory,
    writable: bool = False,
) -> int:
    if rigor is SecurePathRigor.DIRECTORY_IDENTITY:
        raise ValueError("file_open_flags requires a regular-file rigor")
    require_secure_path_capabilities(rigor, error_factory=error_factory)
    access = os.O_RDWR if writable else os.O_RDONLY
    return access | os.O_NOFOLLOW | os.O_NONBLOCK | getattr(os, "O_CLOEXEC", 0)


def _identity(value: os.stat_result) -> tuple[int, int]:
    return value.st_dev, value.st_ino


def open_existing_path(
    path: Path | str,
    *,
    rigor: SecurePathRigor,
    error_factory: ErrorFactory,
    context: str,
    dir_fd: int | None = None,
    wrap_os_errors: bool = True,
) -> tuple[int, os.stat_result]:
    """Open and pin one existing path, with a post-open named recheck."""
    flags = (
        directory_open_flags(error_factory=error_factory)
        if rigor is SecurePathRigor.DIRECTORY_IDENTITY
        else file_open_flags(rigor=rigor, error_factory=error_factory)
    )
    descriptor: int | None = None
    try:
        before = os.stat(path, dir_fd=dir_fd, follow_symlinks=False)
        descriptor = os.open(path, flags, dir_fd=dir_fd)
        opened = validate_opened_path(
            path,
            descriptor,
            rigor=rigor,
            error_factory=error_factory,
            context=context,
            dir_fd=dir_fd,
            expected_identity=_identity(before),
            wrap_os_errors=wrap_os_errors,
        )
        expected_type = (
            stat.S_ISDIR if rigor is SecurePathRigor.DIRECTORY_IDENTITY else stat.S_ISREG
        )
        if not expected_type(before.st_mode):
            expected_name = (
                "directory" if rigor is SecurePathRigor.DIRECTORY_IDENTITY else "regular file"
            )
            raise error_factory(f"{context} is not a {expected_name}")
        if rigor is SecurePathRigor.SINGLE_LINK_FILE_IDENTITY and before.st_nlink != 1:
            raise error_factory(
                f"{context} must have exactly one hard link; mutable hard-link aliases are unsafe"
            )
        result = descriptor
        descriptor = None
        return result, opened
    except FileNotFoundError:
        raise
    except Exception as exc:
        if isinstance(exc, OSError):
            if not wrap_os_errors:
                raise
            if exc.errno in {errno.ELOOP, errno.ENOTDIR}:
                raise error_factory(
                    f"{context} contains a symlink or non-directory component and is unsafe"
                ) from exc
            raise error_factory(f"{context} has an unsafe component or is unavailable") from exc
        raise
    finally:
        if descriptor is not None:
            os.close(descriptor)


def validate_opened_path(
    path: Path | str,
    descriptor: int,
    *,
    rigor: SecurePathRigor,
    error_factory: ErrorFactory,
    context: str,
    dir_fd: int | None = None,
    expected_identity: tuple[int, int] | None = None,
    wrap_os_errors: bool = True,
) -> os.stat_result:
    """Validate one descriptor against its named path after it has been opened."""
    require_secure_path_capabilities(rigor, error_factory=error_factory)
    try:
        opened = os.fstat(descriptor)
        named = os.stat(path, dir_fd=dir_fd, follow_symlinks=False)
    except OSError as exc:
        if not wrap_os_errors:
            raise
        raise error_factory(f"{context} is unsafe or unavailable") from exc
    expected_type = stat.S_ISDIR if rigor is SecurePathRigor.DIRECTORY_IDENTITY else stat.S_ISREG
    if not expected_type(opened.st_mode) or not expected_type(named.st_mode):
        expected_name = (
            "directory" if rigor is SecurePathRigor.DIRECTORY_IDENTITY else "regular file"
        )
        raise error_factory(f"{context} is not a {expected_name}")
    opened_identity = _identity(opened)
    if _identity(named) != opened_identity or (
        expected_identity is not None and expected_identity != opened_identity
    ):
        raise error_factory(f"{context} identity changed while opening")
    if rigor is SecurePathRigor.SINGLE_LINK_FILE_IDENTITY and (
        opened.st_nlink != 1 or named.st_nlink != 1
    ):
        raise error_factory(
            f"{context} must have exactly one hard link; mutable hard-link aliases are unsafe"
        )
    return opened


def open_existing_directory(
    path: Path | str,
    *,
    error_factory: ErrorFactory,
    context: str,
    dir_fd: int | None = None,
    wrap_os_errors: bool = True,
) -> int:
    descriptor, _ = open_existing_path(
        path,
        rigor=SecurePathRigor.DIRECTORY_IDENTITY,
        error_factory=error_factory,
        context=context,
        dir_fd=dir_fd,
        wrap_os_errors=wrap_os_errors,
    )
    return descriptor


def open_existing_file(
    path: Path | str,
    *,
    rigor: SecurePathRigor,
    error_factory: ErrorFactory,
    context: str,
    dir_fd: int | None = None,
    wrap_os_errors: bool = True,
) -> tuple[int, os.stat_result]:
    if rigor is SecurePathRigor.DIRECTORY_IDENTITY:
        raise ValueError("open_existing_file requires a regular-file rigor")
    return open_existing_path(
        path,
        rigor=rigor,
        error_factory=error_factory,
        context=context,
        dir_fd=dir_fd,
        wrap_os_errors=wrap_os_errors,
    )


def _absolute_directory(
    directory: Path | str, *, create: bool, error_factory: ErrorFactory, context: str,
) -> Path:
    absolute_directory = canonicalize_trusted_system_aliases(directory)
    if not Path(absolute_directory.anchor).anchor:
        raise error_factory(f"{context} must resolve to an absolute path: {directory}")
    require_secure_path_capabilities(
        SecurePathRigor.DIRECTORY_IDENTITY,
        error_factory=error_factory,
        extra_dir_fd_operations=((os.mkdir,) if create else ()),
    )
    return absolute_directory


def _open_chain_component(
    component: str,
    path: Path,
    *,
    parent: int,
    create: bool,
    error_factory: ErrorFactory,
    context: str,
    create_mode: int,
) -> tuple[int, os.stat_result]:
    try:
        return open_existing_path(
            component,
            rigor=SecurePathRigor.DIRECTORY_IDENTITY,
            error_factory=error_factory,
            context=f"{context} component {path}",
            dir_fd=parent,
        )
    except FileNotFoundError:
        if not create:
            raise
    try:
        os.mkdir(component, mode=create_mode, dir_fd=parent)
    except FileExistsError:
        pass
    return open_existing_path(
        component,
        rigor=SecurePathRigor.DIRECTORY_IDENTITY,
        error_factory=error_factory,
        context=f"{context} component {path}",
        dir_fd=parent,
    )


def _chain_error(exc: OSError, *, error_factory: ErrorFactory, context: str) -> Exception:
    if exc.errno in {errno.ELOOP, errno.ENOTDIR}:
        return error_factory(f"{context} traverses a symlink or non-directory")
    return exc


def open_directory_chain(
    directory: Path | str,
    *,
    create: bool,
    error_factory: ErrorFactory,
    context: str,
    create_mode: int = 0o777,
) -> list[DirectoryRecord]:
    """Open every component of an absolute path without following links."""
    absolute_directory = _absolute_directory(
        directory, create=create, error_factory=error_factory, context=context,
    )
    anchor = Path(absolute_directory.anchor)
    records: list[DirectoryRecord] = []
    try:
        descriptor, anchor_stat = open_existing_path(
            anchor,
            rigor=SecurePathRigor.DIRECTORY_IDENTITY,
            error_factory=error_factory,
            context=f"{context} anchor",
        )
        records.append((anchor, descriptor, anchor_stat))
        current_path = anchor
        for component in absolute_directory.parts[1:]:
            current_path /= component
            next_descriptor, next_stat = _open_chain_component(
                component, current_path, parent=records[-1][1], create=create,
                error_factory=error_factory, context=context, create_mode=create_mode,
            )
            records.append((current_path, next_descriptor, next_stat))
        return records
    except OSError as exc:
        close_directory_chain(records, raise_errors=False)
        error = _chain_error(exc, error_factory=error_factory, context=context)
        if error is exc:
            raise
        raise error from exc
    except Exception:
        close_directory_chain(records, raise_errors=False)
        raise


class _HeldDirectory:
    """One directory of an operation's held chains: its descriptor and the identity it was opened with."""

    __slots__ = ("key", "path", "name", "descriptor", "opened", "parent", "children", "users", "used")

    def __init__(
        self, key: tuple[str, ...], path: Path, name: str, descriptor: int,
        opened: os.stat_result, parent: _HeldDirectory | None,
    ) -> None:
        self.key = key
        self.path = path
        self.name = name
        self.descriptor = descriptor
        self.opened = opened
        self.parent = parent
        self.children: set[_HeldDirectory] = set()
        self.users = 0
        self.used = 0

    def still_named(self) -> bool:
        """Whether this directory's name in its held parent, or the anchor itself, is still this directory."""
        try:
            if self.parent is None:
                named = os.stat(self.path, follow_symlinks=False)
            else:
                named = os.stat(self.name, dir_fd=self.parent.descriptor, follow_symlinks=False)
        except OSError:
            return False
        return stat.S_ISDIR(named.st_mode) and _identity(named) == _identity(self.opened)


class _HeldDirectories:
    """The directories one operation has used most recently, held open up to a limit until it ends.

    A chain is reused only after every held directory in it is proved to be still named by its
    path, by the same no-follow descriptor-relative stat a fresh open checks; any other directory
    is opened as `open_directory_chain` opens it. Past the limit the least recently used
    directories are closed; a directory is never closed while in use. Once closed, the pool holds
    nothing: each chain it opens is closed when its use ends.
    """

    def __init__(self, *, limit: int) -> None:
        self._limit = limit
        self._lock = threading.Lock()
        self._held: dict[tuple[str, ...], _HeldDirectory] = {}
        self._clock = 0
        self._closed = False

    def acquire(
        self, directory: Path, *, create: bool, error_factory: ErrorFactory, context: str,
        create_mode: int,
    ) -> list[_HeldDirectory]:
        parts = directory.parts
        chain: list[_HeldDirectory] = []
        with self._lock:
            try:
                parent: _HeldDirectory | None = None
                for index, name in enumerate(parts):
                    key = parts[: index + 1]
                    held = self._held.get(key)
                    if held is None or held.parent is not parent or not held.still_named():
                        if held is not None:
                            self._forget(held)
                        held = self._open(
                            key, name, parent, create=create, error_factory=error_factory,
                            context=context, create_mode=create_mode,
                        )
                    held.users += 1
                    chain.append(held)
                    parent = held
            except OSError as exc:
                self._release(chain)
                error = _chain_error(exc, error_factory=error_factory, context=context)
                if error is exc:
                    raise
                raise error from exc
            except Exception:
                self._release(chain)
                raise
        return chain

    def release(self, chain: list[_HeldDirectory]) -> None:
        with self._lock:
            self._release(chain)

    def close(self) -> None:
        """Hold nothing from now on; a directory in use is closed when its use ends."""
        with self._lock:
            self._closed = True
            for held in [held for held in self._held.values() if held.parent is None]:
                self._forget(held)

    def _release(self, chain: list[_HeldDirectory]) -> None:
        self._clock += 1
        for held in chain:
            held.users -= 1
            held.used = self._clock
            if held.users == 0 and self._held.get(held.key) is not held:
                os.close(held.descriptor)
        while len(self._held) > self._limit:
            idle = [held for held in self._held.values() if held.users == 0]
            if not idle:
                break
            self._forget(min(idle, key=lambda held: held.used))

    def _open(
        self, key: tuple[str, ...], name: str, parent: _HeldDirectory | None, *, create: bool,
        error_factory: ErrorFactory, context: str, create_mode: int,
    ) -> _HeldDirectory:
        path = Path(*key)
        if parent is None:
            descriptor, opened = open_existing_path(
                path,
                rigor=SecurePathRigor.DIRECTORY_IDENTITY,
                error_factory=error_factory,
                context=f"{context} anchor",
            )
        else:
            descriptor, opened = _open_chain_component(
                name, path, parent=parent.descriptor, create=create,
                error_factory=error_factory, context=context, create_mode=create_mode,
            )
        held = _HeldDirectory(key, path, name, descriptor, opened, parent)
        if not self._closed:
            self._held[key] = held
            if parent is not None:
                parent.children.add(held)
        return held

    def _forget(self, held: _HeldDirectory) -> None:
        """Stop holding a directory and everything held beneath it; close what is not in use."""
        for child in list(held.children):
            self._forget(child)
        if self._held.get(held.key) is held:
            del self._held[held.key]
        if held.parent is not None:
            held.parent.children.discard(held)
        if held.users == 0:
            os.close(held.descriptor)


_operation: ContextVar[_HeldDirectories | None] = ContextVar("feedbax_directory_operation", default=None)


@contextmanager
def directory_operation() -> Iterator[None]:
    """Hold the directory chains `directory_chain` opens for this block, and close them when it ends.

    Mark one operation with it: a Studio request, a Host request or delivery, a command. Calls in
    this context, and in threads that copy it, share the operation's descriptors; an operation
    begun inside another is part of it.
    """
    if _operation.get() is not None:
        yield
        return
    pool = _HeldDirectories(limit=64)
    token = _operation.set(pool)
    try:
        yield
    finally:
        _operation.reset(token)
        pool.close()


def end_directory_operation() -> None:
    """Close the current operation's held directories before its block ends, such as when a response starts."""
    pool = _operation.get()
    if pool is not None:
        pool.close()


@contextmanager
def directory_chain(
    directory: Path | str,
    *,
    create: bool,
    error_factory: ErrorFactory,
    context: str,
    create_mode: int = 0o777,
) -> Iterator[list[DirectoryRecord]]:
    """Yield the open chain of every component of an absolute path, reached without following links.

    Within a `directory_operation` the descriptors stay open between uses until the operation
    ends, and each use first proves the held chain still names the path; outside one the chain is
    closed when the block ends. Threads share them, so a caller uses them only as the directory of
    descriptor-relative calls: it never closes one or reads a directory stream through one. The
    stat of each record is the one its directory was opened with.
    """
    pool = _operation.get()
    if pool is None:
        records = open_directory_chain(
            directory, create=create, error_factory=error_factory, context=context,
            create_mode=create_mode,
        )
        try:
            yield records
        finally:
            close_directory_chain(records)
        return
    absolute_directory = _absolute_directory(
        directory, create=create, error_factory=error_factory, context=context,
    )
    chain = pool.acquire(
        absolute_directory, create=create, error_factory=error_factory, context=context,
        create_mode=create_mode,
    )
    try:
        yield [(held.path, held.descriptor, held.opened) for held in chain]
    finally:
        pool.release(chain)


def recheck_directory_chain(
    records: list[DirectoryRecord],
    *,
    error_factory: ErrorFactory,
    context: str,
) -> None:
    """Prove an open chain still names the same external directories."""
    for path, descriptor, initial_stat in records:
        try:
            descriptor_stat = os.fstat(descriptor)
            path_stat = os.stat(path, follow_symlinks=False)
        except OSError as exc:
            raise error_factory(f"{context} disappeared during the operation: {path}") from exc
        expected_identity = _identity(initial_stat)
        if (
            not stat.S_ISDIR(descriptor_stat.st_mode)
            or not stat.S_ISDIR(path_stat.st_mode)
            or _identity(descriptor_stat) != expected_identity
            or _identity(path_stat) != expected_identity
        ):
            raise error_factory(f"{context} identity changed during the operation: {path}")


def close_descriptors(descriptors: Iterable[int], *, raise_errors: bool = True) -> None:
    """Close every descriptor even when an earlier close fails."""
    first_error: OSError | None = None
    for descriptor in descriptors:
        try:
            os.close(descriptor)
        except OSError as exc:
            if first_error is None:
                first_error = exc
    if raise_errors and first_error is not None:
        raise first_error


def close_directory_chain(
    records: list[DirectoryRecord],
    *,
    raise_errors: bool = True,
) -> None:
    close_descriptors(
        (descriptor for _, descriptor, _ in reversed(records)),
        raise_errors=raise_errors,
    )


def take_directory_chain_leaf(records: list[DirectoryRecord]) -> int:
    """Transfer the leaf descriptor while reliably closing its ancestors."""
    if not records:
        raise ValueError("a directory chain must contain at least its anchor")
    leaf_descriptor = records[-1][1]
    try:
        close_descriptors(descriptor for _, descriptor, _ in reversed(records[:-1]))
    except Exception:
        close_descriptors((leaf_descriptor,), raise_errors=False)
        raise
    records.clear()
    return leaf_descriptor
