# This module is part of GitPython and is released under the
# 3-Clause BSD License: https://opensource.org/license/bsd-3-clause/

"""Read access limited to a repository's own object database.

The regular :class:`~git.repo.base.Repo` object database resolves objects
through the ``git`` binary, which transparently consults alternates (shared
object stores), replacement references and any other configured object
directory. A repository that was readable through such a shared store can
therefore become unreadable once it is moved away from it.

This module provides a self-contained read path that only ever looks at loose
objects and packs inside ``<common_dir>/objects``. It neither spawns ``git``
nor reads configuration or environment variables, so moving the repository,
removing its alternates or deleting replacement references cannot change what
is considered available.
"""

__all__ = [
    "LocalObjectDB",
    "local_commit_tree",
    "local_object_id",
    "local_snapshot_gaps",
    "local_tree",
    "write_local_archive",
]

from binascii import b2a_hex
import contextlib
import os
import os.path as osp
import re
import tarfile

from gitdb.db.base import CompoundDB
from gitdb.db.loose import LooseObjectDB
from gitdb.db.pack import PackedDB
from gitdb.exc import BadObject
from gitdb.typ import str_blob_type, str_commit_type, str_tree_type

from git.objects.blob import Blob
from git.objects.fun import tree_entries_from_data
from git.objects.submodule.base import Submodule
from git.objects.tree import Tree
from git.util import join_path, stream_copy

# typing ----------------------------------------------------------------------

from typing import Any, BinaryIO, Dict, List, Optional, Sequence, Set, Tuple, TYPE_CHECKING

from git.types import PathLike

if TYPE_CHECKING:
    from git.repo.base import Repo

# -----------------------------------------------------------------------------

_HEX_SHA_RE = re.compile(r"^[0-9a-f]{40}$")

# Git tree entry mode bits, mirroring the constants on
# :class:`~git.objects.tree.Tree`.
_MODE_TREE = 0o040000
_MODE_BLOB = 0o100644
_MODE_EXEC = 0o100755
_MODE_LINK = 0o120000
_MODE_GITLINK = 0o160000

# Modes that refer to a blob (regular files and symbolic links, whose target
# text is itself stored as a blob).
_BLOB_MODES = (_MODE_BLOB, _MODE_EXEC, _MODE_LINK)


class LocalObjectDB(CompoundDB):
    """An object database reading only ``<common_dir>/objects``.

    Loose objects and pack files of the repository's own object directory are
    consulted. Alternates (``objects/info/alternates``), external object
    directories and replacement references are deliberately ignored, and no
    ``git`` process is involved.
    """

    def __init__(self, objects_dir: str) -> None:
        super().__init__()
        self._objects_dir = objects_dir

    def _set_cache_(self, attr: str) -> None:
        if attr == "_dbs":
            dbs: List[Any] = []
            packs_dir = osp.join(self._objects_dir, "pack")
            if osp.isdir(packs_dir):
                dbs.append(PackedDB(packs_dir))
            dbs.append(LooseObjectDB(self._objects_dir))
            self._dbs = dbs
        else:
            super()._set_cache_(attr)

    def root_path(self) -> str:
        """:return: The ``objects`` directory this database was built on."""
        return self._objects_dir


def local_object_id(commit_id: Any) -> str:
    """Validate `commit_id` as a 40 character lowercase hexadecimal string.

    :return:
        The validated `commit_id` unchanged.

    :raise ValueError:
        If `commit_id` is not a :class:`str` of exactly 40 lowercase hex
        characters.
    """
    if not isinstance(commit_id, str) or _HEX_SHA_RE.match(commit_id) is None:
        raise ValueError("commit_id must be a 40 character lowercase hexadecimal string, got %r" % (commit_id,))
    return commit_id


def _hexsha(binsha: bytes) -> str:
    return b2a_hex(binsha).decode("ascii")


def _read_object(odb: LocalObjectDB, binsha: bytes, expected_type: bytes) -> Tuple[str, bytes]:
    """Read and type-check one object from the local database.

    :return:
        Tuple of the object's hex id and its raw data.

    :raise ValueError:
        If the object cannot be read locally or has a different type than
        `expected_type`.
    """
    hexsha = _hexsha(binsha)
    try:
        ostream = odb.stream(binsha)
    except BadObject as ex:
        raise ValueError("Object %s is not available in the local object database" % hexsha) from ex
    if ostream.type != expected_type:
        raise ValueError(
            "Object %s has type %r, expected %r" % (hexsha, ostream.type.decode("ascii"), expected_type.decode("ascii"))
        )
    return hexsha, ostream.read()


def _parse_commit(data: bytes) -> Tuple[bytes, int]:
    """Extract the root tree binary sha and the committer time from a commit.

    :raise ValueError:
        If the commit object does not contain a parseable ``tree`` header.
    """
    tree_binsha: Optional[bytes] = None
    committed_date = 0
    for line in data.split(b"\n"):
        if not line:
            # The blank line separates the headers from the commit message.
            break
        if line.startswith(b"tree "):
            raw = line[5:].strip()
            if len(raw) == 40:
                tree_binsha = bytes.fromhex(raw.decode("ascii"))
        elif line.startswith(b"committer "):
            # "committer Name <email> <unixtime> <tz>".
            parts = line.rsplit(b" ", 2)
            if len(parts) >= 2:
                try:
                    committed_date = int(parts[1])
                except ValueError:
                    committed_date = 0
    if tree_binsha is None:
        raise ValueError("Commit object does not contain a valid tree header")
    return tree_binsha, committed_date


def local_commit_tree(odb: LocalObjectDB, commit_id: str) -> Tuple[bytes, int]:
    """Resolve the validated `commit_id` to its root tree via local objects.

    :return:
        Tuple of the root tree's binary sha and the committer timestamp.

    :raise ValueError:
        If the commit cannot be read locally or is not a commit object.
    """
    _, data = _read_object(odb, bytes.fromhex(commit_id), str_commit_type)
    return _parse_commit(data)


def _check_tree(odb: LocalObjectDB, tree_binsha: bytes, gaps: Set[str]) -> None:
    """Recursively verify that one tree and all its blob entries are local.

    A subtree that cannot be read is recorded by itself; its siblings are
    still examined. Blob and symlink entries require a local blob object.
    Submodule gitlinks and their target commits are intentionally skipped.
    """
    hexsha = _hexsha(tree_binsha)
    try:
        _, data = _read_object(odb, tree_binsha, str_tree_type)
    except ValueError:
        gaps.add(hexsha)
        return
    for entry_binsha, mode, _name in tree_entries_from_data(data):
        if mode == _MODE_TREE:
            _check_tree(odb, entry_binsha, gaps)
        elif mode in _BLOB_MODES:
            entry_hexsha = _hexsha(entry_binsha)
            try:
                _read_object(odb, entry_binsha, str_blob_type)
            except ValueError:
                gaps.add(entry_hexsha)
        # Gitlinks (submodules) and any other modes have no object to verify.


def local_snapshot_gaps(repo: "Repo", commit_id: Any) -> Tuple[str, ...]:
    """Return the object ids missing from the repository's own object database.

    The commit, its root tree, every reachable subtree and every blob (including
    the target text stored for symbolic links) are checked using only loose
    objects and packs below ``<common_dir>/objects``. Parent commits and
    submodule target commits are not inspected.

    :param repo:
        The repository whose local object database is checked.

    :param commit_id:
        A 40 character lowercase hexadecimal commit id.

    :return:
        Sorted tuple of hex object ids that are unreadable locally or have an
        unexpected type. An empty tuple means the whole snapshot is local.

    :raise ValueError:
        If `commit_id` is not a valid 40 character lowercase hex string.
    """
    commit_id = local_object_id(commit_id)
    odb = LocalObjectDB(osp.join(repo.common_dir, "objects"))
    gaps: Set[str] = set()
    try:
        tree_binsha, _committed_date = local_commit_tree(odb, commit_id)
    except ValueError:
        gaps.add(commit_id)
        return tuple(sorted(gaps))
    _check_tree(odb, tree_binsha, gaps)
    return tuple(sorted(gaps))


def local_tree(repo: "Repo", commit_id: Any) -> Tree:
    """Return a root :class:`~git.objects.tree.Tree` backed by local objects.

    Traversal, path based subtree access and
    :attr:`~git.objects.blob.Blob.data_stream` on the returned objects only
    touch the repository's own object database. Failures surface as
    :exc:`ValueError` at the point where an object is read.

    :raise ValueError:
        If `commit_id` is malformed or the commit/tree is not locally readable.
    """
    commit_id = local_object_id(commit_id)
    odb = LocalObjectDB(osp.join(repo.common_dir, "objects"))
    tree_binsha, _committed_date = local_commit_tree(odb, commit_id)
    # Reading the root tree up front turns a missing root into ValueError here,
    # matching the failure behaviour of the regular ``repo.tree`` entry point.
    _read_object(odb, tree_binsha, str_tree_type)
    tree_cls = _make_local_tree_cls(odb)
    return tree_cls(repo, tree_binsha, _MODE_TREE << 12, "")


def _make_local_blob_cls(odb: LocalObjectDB) -> type:
    """Build a :class:`Blob` subclass whose reads never leave the local db."""

    class LocalBlob(Blob):
        __slots__ = ()

        @property
        def data_stream(self) -> Any:
            try:
                ostream = odb.stream(self.binsha)
            except BadObject as ex:
                raise ValueError("Blob %s is not available in the local object database" % self.hexsha) from ex
            if ostream.type != str_blob_type:
                raise ValueError("Object %s has type %r, expected 'blob'" % (self.hexsha, ostream.type.decode("ascii")))
            return ostream

        def stream_data(self, ostream: BinaryIO) -> "LocalBlob":
            stream_copy(self.data_stream, ostream)
            return self

    LocalBlob.__name__ = "LocalBlob"
    return LocalBlob


def _make_local_tree_cls(odb: LocalObjectDB) -> type:
    """Build a :class:`Tree` subclass bound to the local object database."""
    local_blob_cls = _make_local_blob_cls(odb)
    local_tree_cls: Optional[type] = None

    class LocalTree(Tree):
        __slots__ = ()

        def _set_cache_(self, attr: str) -> None:
            if attr == "_cache":
                try:
                    ostream = odb.stream(self.binsha)
                    data = ostream.read()
                except BadObject as ex:
                    raise ValueError("Tree %s is not available in the local object database" % self.hexsha) from ex
                if ostream.type != str_tree_type:
                    raise ValueError(
                        "Object %s has type %r, expected 'tree'" % (self.hexsha, ostream.type.decode("ascii"))
                    )
                self._cache = tree_entries_from_data(data)
            else:
                super()._set_cache_(attr)

        def _iter_convert_to_object(self, iterable: Any) -> Any:
            assert local_tree_cls is not None
            type_map = {
                Tree.tree_id: local_tree_cls,
                Tree.blob_id: local_blob_cls,
                Tree.symlink_id: local_blob_cls,
                Tree.commit_id: Submodule,
            }
            for binsha, mode, name in iterable:
                path = join_path(self.path, name)
                try:
                    yield type_map[mode >> 12](self.repo, binsha, mode, path)
                except KeyError as ex:
                    raise TypeError("Unknown mode %o found in tree data for path '%s'" % (mode, path)) from ex

    local_tree_cls = LocalTree
    LocalTree.__name__ = "LocalTree"
    return LocalTree


# export-ignore handling -----------------------------------------------------


class _ExportIgnoreRules:
    """The ``export-ignore`` rules collected from in-tree ``.gitattributes``."""

    def __init__(self) -> None:
        # Each rule is (pattern components, anchored, directory_only). Rules
        # are stored per the directory of the .gitattributes file they came
        # from, using repository-relative directory paths ("" at the root).
        self._by_dir: Dict[str, List[Tuple[Sequence[str], bool, bool]]] = {}

    def add_attributes(self, dir_path: PathLike, text: bytes) -> None:
        dir_key = os.fspath(dir_path)
        rules = self._by_dir.setdefault(dir_key, [])
        for raw_line in text.split(b"\n"):
            line = raw_line.strip()
            if not line or line.startswith(b"#"):
                continue
            parts = line.split()
            if len(parts) < 2:
                continue
            pattern = parts[0].decode("utf-8", "surrogateescape")
            if not any(_is_export_ignore(part) for part in parts[1:]):
                continue
            rules.append(_compile_pattern(pattern))

    def is_ignored(self, path_parts: Sequence[str], is_dir: bool) -> bool:
        for dir_path, rules in self._by_dir.items():
            base = tuple(p for p in dir_path.split("/") if p) if dir_path else ()
            for components, anchored, directory_only in rules:
                if directory_only and not is_dir:
                    continue
                if anchored:
                    target = path_parts[len(base) :]
                    if _components_match(target, components):
                        return True
                else:
                    # An unanchored pattern matches at any depth below (and
                    # including) the attributes directory.
                    tail = path_parts[len(base) :]
                    for start in range(len(tail)):
                        if _components_match(tail[start : start + len(components)], components):
                            return True
        return False


def _is_export_ignore(attribute: bytes) -> bool:
    if attribute == b"export-ignore":
        return True
    if attribute.startswith(b"export-ignore="):
        value = attribute.split(b"=", 1)[1].lower()
        return value in (b"true", b"1", b"yes", b"on")
    return False


def _compile_pattern(pattern: str) -> Tuple[Sequence[str], bool, bool]:
    """Turn an export-ignore pattern into (components, anchored, dir_only)."""
    directory_only = pattern.endswith("/")
    if directory_only:
        pattern = pattern[:-1]
    anchored = pattern.startswith("/")
    if anchored:
        pattern = pattern[1:]
    elif "/" in pattern.rstrip("/"):
        # A pattern containing a slash (other than a trailing one) is anchored
        # to the directory of the .gitattributes file.
        anchored = True
    components = tuple(piece for piece in pattern.split("/") if piece)
    return components, anchored, directory_only


def _components_match(path_parts: Sequence[str], pattern_parts: Sequence[str]) -> bool:
    if len(path_parts) != len(pattern_parts):
        return False
    import fnmatch

    return all(fnmatch.fnmatchcase(part, pat) for part, pat in zip(path_parts, pattern_parts))


def _collect_export_rules(
    odb: LocalObjectDB, tree_binsha: bytes, dir_path: PathLike, rules: _ExportIgnoreRules
) -> None:
    """Walk a tree and gather every in-tree ``.gitattributes`` file's rules."""
    try:
        ostream = odb.stream(tree_binsha)
        data = ostream.read()
    except BadObject:
        # The upfront snapshot check guarantees all objects are present; let
        # missing objects surface through the regular read error handling.
        return
    for entry_binsha, mode, name in tree_entries_from_data(data):
        entry_path = join_path(dir_path, name)
        if mode == _MODE_TREE:
            _collect_export_rules(odb, entry_binsha, entry_path, rules)
        elif mode in _BLOB_MODES and name == ".gitattributes":
            try:
                blob_stream = odb.stream(entry_binsha)
                rules.add_attributes(dir_path, blob_stream.read())
            except BadObject:
                continue


# tar writing ----------------------------------------------------------------

# A planned archive entry: (archive path, git mode, object stream or None).
# For files and symlinks the stream is opened up front and kept alive for the
# whole archive so that moving the underlying objects after writing starts
# cannot break the output; directories carry a ``None`` stream.
_ArchiveEntry = Tuple[str, int, Optional[Any]]


def _tar_mode(mode: int) -> int:
    """Map a git tree entry mode to the permission bits stored in the tar."""
    if mode == _MODE_LINK:
        return 0o777
    if mode == _MODE_EXEC:
        return 0o775
    if mode == _MODE_BLOB:
        return 0o664
    # Directories (including submodule placeholders) use git's 0775.
    return 0o775


def _plan_tree_entries(
    odb: LocalObjectDB,
    tree_binsha: bytes,
    dir_parts: Tuple[str, ...],
    rules: _ExportIgnoreRules,
    entries: List[_ArchiveEntry],
    held_streams: List[Any],
) -> None:
    """Plan the tar entries of one tree while holding every object stream.

    Opening the streams here (rather than while writing) means the underlying
    loose files and pack memory maps stay readable even if the objects are
    moved or deleted once the output stream receives its first byte.
    """
    tree_stream = odb.stream(tree_binsha)
    if tree_stream.type != str_tree_type:
        raise ValueError(
            "Object %s has type %r, expected 'tree'" % (_hexsha(tree_binsha), tree_stream.type.decode("ascii"))
        )
    held_streams.append(tree_stream)
    tree_entries = tree_entries_from_data(tree_stream.read())
    for entry_binsha, mode, name in tree_entries:
        entry_parts = dir_parts + (name,)
        is_dir = mode == _MODE_TREE or mode == _MODE_GITLINK
        if rules.is_ignored(entry_parts, is_dir):
            continue
        entry_name = "/".join(entry_parts)
        if mode == _MODE_GITLINK:
            # Submodules are archived as empty directories only.
            entries.append((entry_name, _MODE_TREE, None))
            continue
        if mode == _MODE_TREE:
            entries.append((entry_name, _MODE_TREE, None))
            _plan_tree_entries(odb, entry_binsha, entry_parts, rules, entries, held_streams)
            continue
        if mode not in _BLOB_MODES:
            raise ValueError("Unsupported tree entry mode %o for %r" % (mode, entry_name))
        blob_stream = odb.stream(entry_binsha)
        if blob_stream.type != str_blob_type:
            raise ValueError(
                "Object %s has type %r, expected 'blob'" % (_hexsha(entry_binsha), blob_stream.type.decode("ascii"))
            )
        held_streams.append(blob_stream)
        entries.append((entry_name, mode, blob_stream))
    # END for each tree entry


def _add_directory(tar: tarfile.TarFile, name: str, mtime: int) -> None:
    info = tarfile.TarInfo(name + "/")
    info.type = tarfile.DIRTYPE
    info.mode = 0o775
    info.mtime = mtime
    tar.addfile(info)


def write_local_archive(
    repo: "Repo",
    ostream: BinaryIO,
    commit_id: Any,
) -> "Repo":
    """Write a tar archive of `commit_id` using only the local object store.

    The full snapshot is verified and every required object stream is opened
    before the first byte is written, so a non-rewindable output stream never
    receives partial output when objects are missing, and moving or deleting
    the underlying objects while writing is in progress cannot truncate the
    archive. Blob contents are streamed one file at a time; neither the whole
    archive nor all blob contents are held in memory simultaneously.

    :raise ValueError:
        If `commit_id` is malformed, objects are missing/of the wrong type or
        unsupported archive options were requested.
    """
    commit_id = local_object_id(commit_id)
    odb = LocalObjectDB(osp.join(repo.common_dir, "objects"))
    gaps = local_snapshot_gaps(repo, commit_id)
    if gaps:
        raise ValueError("Cannot archive commit %s: missing local objects %s" % (commit_id, ", ".join(gaps)))
    tree_binsha, committed_date = local_commit_tree(odb, commit_id)

    rules = _ExportIgnoreRules()
    _collect_export_rules(odb, tree_binsha, "", rules)

    # Plan and pin every object before touching the output stream. Only memory
    # maps and file handles are retained, never the decoded blob contents.
    entries: List[_ArchiveEntry] = []
    held_streams: List[Any] = []
    _plan_tree_entries(odb, tree_binsha, (), rules, entries, held_streams)
    try:
        with tarfile.open(fileobj=ostream, mode="w", format=tarfile.PAX_FORMAT) as tar:
            for entry_name, mode, blob_stream in entries:
                if mode == _MODE_TREE:
                    _add_directory(tar, entry_name, committed_date)
                    continue
                assert blob_stream is not None
                info = tarfile.TarInfo(entry_name)
                info.mtime = committed_date
                info.mode = _tar_mode(mode)
                if mode == _MODE_LINK:
                    target = blob_stream.read().decode("utf-8", "surrogateescape")
                    info.type = tarfile.SYMTYPE
                    info.linkname = target
                    info.size = 0
                    tar.addfile(info)
                else:
                    info.type = tarfile.REGTYPE
                    info.size = blob_stream.size
                    tar.addfile(info, blob_stream.stream)
            # END for each planned entry
    finally:
        for held in held_streams:
            close = getattr(held, "close", None)
            if close is not None:
                with contextlib.suppress(Exception):
                    close()
    return repo
