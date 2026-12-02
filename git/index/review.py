# This module is part of GitPython and is released under the
# 3-Clause BSD License: https://opensource.org/license/bsd-3-clause/

"""Review and later publish a snapshot of the default index.

The workflow implemented here separates reviewing the currently staged content
from committing it:

1. :meth:`~git.index.base.IndexFile.review_staged` captures an immutable
   snapshot of the staged tree together with the commit the target branch
   points to at review time.
2. The index may keep being used normally afterwards; the snapshot is not
   affected.
3. :meth:`~git.index.base.IndexFile.commit_reviewed` runs the commit hooks
   against an index containing the reviewed tree and, if it is still current,
   advances the target branch to a new commit with exactly that tree.
"""

__all__ = ["StagedReview", "parse_raw_diff_lines", "parse_ls_tree_entries"]

from binascii import b2a_hex
import contextlib
import os
import os.path as osp
from stat import S_IFDIR, S_IFLNK
import tempfile
from types import MappingProxyType

from gitdb.util import LockedFD

from git.compat import defenc
from git.objects.commit import Commit
from git.objects.fun import traverse_tree_recursive
from git.util import hex_to_bin

from .fun import S_IFGITLINK, index_path_bytes, run_commit_hook
from .typ import IndexEntry

# typing ----------------------------------------------------------------------

from typing import Dict, Mapping, NamedTuple, Optional, Tuple, TYPE_CHECKING

from git.types import PathLike

if TYPE_CHECKING:
    from git.repo import Repo

    from .base import IndexFile

# ---------------------------------------------------------------------------------

# A single side of a change: ``(mode, hexsha)`` or ``None`` if the path is
# absent on that side.
ChangeSide = Optional[Tuple[int, str]]

# A full change record as exposed on :class:`StagedReview`.
ChangeTuple = Tuple[PathLike, ChangeSide, ChangeSide]


class StagedReview(NamedTuple):
    """Immutable snapshot of the staged tree taken at review time.

    Instances are created by
    :meth:`~git.index.base.IndexFile.review_staged` and must not be instantiated
    directly. All information needed to inspect or later publish the reviewed
    version is captured here, so subsequent edits to the index or working tree
    never affect the snapshot.

    Attributes:
        repo: The repository the review belongs to.
        branch: Full reference name of the target branch, e.g.
            ``refs/heads/master``.
        base_sha: Hex SHA of the commit the target branch pointed to when the
            review was created. The published commit's only parent is this
            commit.
        tree_binsha: Binary SHA of the reviewed tree, as written to the object
            database at review time.
        entries: Read-only mapping of repository-relative path to
            ``(mode, binary blob SHA)`` for every non-tree entry (blobs,
            symlinks and submodules) in the reviewed tree.
        changes: Tuple of ``(path, before, after)`` tuples, sorted by path,
            comparing the base commit's tree with the reviewed tree. Each side
            is either ``None`` (the path is missing) or a
            ``(integer mode, hex object ID)`` tuple. A pure mode change shows
            up as a change as well; renames are represented as a deletion and
            an addition because matching is done by path.
    """

    repo: "Repo"
    branch: str
    base_sha: str
    tree_binsha: bytes
    entries: Mapping[str, Tuple[int, bytes]]
    changes: Tuple[ChangeTuple, ...]

    def read_staged(self, path: PathLike) -> bytes:
        """Return the raw bytes of the blob at `path` in the reviewed tree.

        For symlinks, the raw bytes are the contents of the link target text,
        exactly as stored in the object database.

        :param path:
            Repository-relative path of the entry to read.

        :return:
            Raw bytes of the stored blob.

        :raise KeyError:
            If `path` does not exist in the reviewed tree.

        :raise ValueError:
            If `path` refers to a directory or to a submodule, neither of which
            can be read as a blob.
        """
        norm_path = _normalize_path(path)
        try:
            mode, binsha = self.entries[norm_path]
        except KeyError:
            # Directories have entries below them but no entry of their own.
            if any(entry_path.startswith(norm_path + "/") for entry_path in self.entries):
                raise ValueError("Path %r is a directory, not a blob" % norm_path) from None
            raise KeyError(norm_path) from None
        # END distinguish missing paths from directories

        if mode == S_IFGITLINK:
            raise ValueError("Path %r is a submodule, not a blob" % norm_path)
        # END handle submodules (gitlinks)

        if mode == S_IFLNK:
            # Symlinks store their target text as the blob content.
            return self.repo.odb.stream(binsha).read()
        if mode & S_IFDIR:
            raise ValueError("Path %r cannot be read as a blob" % norm_path)
        # END handle non-regular entries

        return self.repo.odb.stream(binsha).read()


def _normalize_path(path: PathLike) -> str:
    """Return the repository-relative form of `path` without leading/trailing slashes.

    Only ``/`` separates directories: backslashes, spaces and newlines are
    ordinary name characters and are kept untouched. Surrogates produced when
    reading an index entry with non-UTF-8 bytes are preserved, so the result
    matches the keys of :attr:`StagedReview.entries`.
    """
    return os.fspath(path).strip("/")


def _hexsha(binsha: bytes) -> str:
    return b2a_hex(binsha).decode("ascii")


def parse_raw_diff_lines(data: bytes) -> Tuple[ChangeTuple, ...]:
    """Parse the output of ``git diff --raw`` (without ``-z``) into change tuples.

    This accepts the same line-oriented format produced by
    :manpage:`git-diff(1)` with ``--raw`` (one record per line, a leading colon,
    octal modes, full hex object IDs, a status letter and tab-separated paths)
    and turns it into the ``(path, before, after)`` shape used by
    :attr:`StagedReview.changes`:

    * each side is ``None`` when the corresponding mode or object ID is null
      (all-zero), otherwise it is an ``(integer mode, hex object ID)`` tuple;
    * a rename or copy (status ``R``/``C``) is represented as one deletion and
      one addition, keyed by the source and destination path respectively;
    * the result is sorted by path.

    Quoted paths (``git`` quotes unusual bytes in this format) are unquoted
    including the common backslash escapes.

    :param data:
        Raw bytes as printed by ``git diff --raw`` or ``git diff-index
        --raw``.
    """
    changes: Dict[str, Tuple[ChangeSide, ChangeSide]] = {}

    def side(mode_text: str, sha_text: str) -> ChangeSide:
        if mode_text == "0" * 6 or sha_text == "0" * 40:
            return None
        return (int(mode_text, 8), sha_text)

    for raw_line in data.splitlines():
        if not raw_line:
            continue
        line = raw_line.decode(defenc)
        # Records look like:
        #   :100644 100644 <old-sha> <new-sha> M<TAB>path
        # Renames/copies carry two tab-separated paths instead of one:
        #   :100644 100644 <old-sha> <new-sha> R100<TAB>old<TAB>new
        # Real git always separates the status from the path with a tab; some
        # captured fixtures use spaces, which we accept as well.
        if "\t" in line:
            header, paths_part = line.split("\t", 1)
        else:
            # Split off the status token (the fifth whitespace-separated token)
            # and treat the remainder, without surrounding whitespace, as path.
            parts = line.strip().split(None, 5)
            if len(parts) < 6:
                continue
            header = " ".join(parts[:5])
            paths_part = parts[5]
        tokens = header.lstrip(":").split()
        if len(tokens) < 5:
            continue
        old_mode, new_mode, old_sha, new_sha, status = tokens[:5]
        before = side(old_mode, old_sha)
        after = side(new_mode, new_sha)
        paths = [_unquote_git_path(p) for p in paths_part.split("\t") if p]
        if status[:1] in ("R", "C"):
            # Source path keeps the old side, destination path the new one:
            # a rename is therefore one deletion and one addition.
            if paths:
                changes[paths[0]] = (before, None)
            if len(paths) > 1:
                changes[paths[1]] = (None, after)
            continue
        # END handle renames and copies
        path = paths[0] if paths else ""
        changes[path] = (before, after)
    # END parse each raw record

    return tuple((path, before, after) for path, (before, after) in sorted(changes.items()))


def _unquote_git_path(path: str) -> str:
    """Decode a possibly C-quoted path as emitted by git's non-``-z`` output."""
    if not (path.startswith('"') and path.endswith('"')):
        return path
    text = path[1:-1]
    out = []
    i = 0
    while i < len(text):
        char = text[i]
        if char != "\\":
            out.append(char)
            i += 1
            continue
        i += 1
        esc = text[i] if i < len(text) else ""
        simple = {"n": "\n", "t": "\t", "r": "\r", '"': '"', "\\": "\\"}
        if esc in simple:
            out.append(simple[esc])
            i += 1
        elif esc.isdigit():
            octal = text[i : i + 3]
            out.append(chr(int(octal, 8)))
            i += 3
        else:
            out.append(esc)
            i += 1
    # END unquote loop
    return "".join(out)


def parse_ls_tree_entries(data: bytes) -> Dict[str, Tuple[int, str]]:
    """Parse the output of :manpage:`git-ls-tree(1)` into a path-keyed mapping.

    Each input line has the shape::

        <mode> <type> <object ID>\\t<path>

    and the returned mapping associates every path with an
    ``(integer mode, hex object ID)`` tuple. Tree (directory) entries are
    included as well, which mirrors how directories are distinguishable from
    blobs and submodules when reviewing staged content.
    """
    entries: Dict[str, Tuple[int, str]] = {}
    for raw_line in data.splitlines():
        if not raw_line:
            continue
        meta, _, path = raw_line.decode(defenc).partition("\t")
        mode_text, _type, sha = meta.split()
        entries[path] = (int(mode_text, 8), sha)
    return entries


def _is_merging(index: "IndexFile") -> bool:
    """:return: ``True`` if the repository or index are in the middle of a merge."""
    # Git records an ongoing merge through MERGE_HEAD and/or unmerged index
    # entries (stages 1, 2 or 3).
    if osp.isfile(osp.join(index.repo.common_dir, "MERGE_HEAD")):
        return True
    return any(entry.stage != 0 for entry in index.entries.values())


def _review_changes(
    repo: "Repo", base_commit: "Commit", staged_entries: Dict[str, Tuple[int, bytes]]
) -> Tuple[ChangeTuple, ...]:
    """Compute the sorted ``(path, before, after)`` tuples for a review."""
    base_entries = {
        path: (mode, binsha) for binsha, mode, path in traverse_tree_recursive(repo.odb, base_commit.tree.binsha, "")
    }

    changes: Dict[str, Tuple[ChangeSide, ChangeSide]] = {}
    for path, (mode, binsha) in base_entries.items():
        changes[path] = ((mode, _hexsha(binsha)), None)
    for path, (mode, binsha) in staged_entries.items():
        before = changes[path][0] if path in changes else None
        changes[path] = (before, (mode, _hexsha(binsha)))
    # END collect both sides

    result = []
    # Git orders paths by their raw byte values; sorting the decoded strings
    # would put paths with lone surrogates (non-UTF-8 bytes) in a different
    # place than the order git uses.
    for path in sorted(changes, key=index_path_bytes):
        before, after = changes[path]
        if before is not None and after is not None and before == after:
            # Unchanged paths are not part of the review diff.
            continue
        result.append((path, before, after))
    # END build sorted result
    return tuple(result)


def review_staged(index: "IndexFile", branch: str) -> StagedReview:
    """Capture an immutable :class:`StagedReview` of the current index.

    See :meth:`IndexFile.review_staged <git.index.base.IndexFile.review_staged>`
    for the public documentation.
    """
    repo = index.repo
    if repo.bare:
        raise ValueError("Staged reviews require a non-bare repository")
    # END handle bare repositories
    if index._file_path != index._index_path():
        raise ValueError("Staged reviews are only supported for the default index")
    # END handle non-default index files
    if not isinstance(branch, str) or not branch.startswith("refs/heads/"):
        raise ValueError("Branch must be an existing full branch reference like 'refs/heads/master': %r" % branch)
    # END validate branch name shape
    try:
        base_commit = repo.commit(branch)
    except Exception as ex:
        raise ValueError("Branch %r does not point to a valid commit" % branch) from ex
    # END validate that the branch exists
    if _is_merging(index):
        raise ValueError("Cannot review the index while a merge is in progress")
    # END handle ongoing merges

    # Snapshot the stage-0 entries. Writing the tree also makes sure every
    # referenced object exists in the object database. Neither the working tree
    # nor the on-disk index is touched.
    staged_entries: Dict[str, Tuple[int, bytes]] = {}
    for entry in index._entries_sorted():
        if entry.stage != 0:
            # Unmerged entries were already rejected above; keep the guard to
            # stay explicit and to avoid writing invalid trees.
            raise ValueError("Cannot review an index with unmerged entries")
        staged_entries[str(entry.path)] = (entry.mode, entry.binsha)
    # END collect staged entries

    tree = index.write_tree()
    changes = _review_changes(repo, base_commit, staged_entries)

    return StagedReview(
        repo=repo,
        branch=branch,
        base_sha=base_commit.hexsha,
        tree_binsha=tree.binsha,
        # A read-only mapping keeps the whole snapshot immutable even though
        # NamedTuple does not protect mutable attribute values by itself.
        entries=MappingProxyType(staged_entries),
        changes=changes,
    )


def _write_review_index(repo: "Repo", review: StagedReview) -> "IndexFile":
    """Write the reviewed tree to a temporary index file and return it."""
    from .base import IndexFile

    fd, tmp_path = tempfile.mkstemp(prefix="review-index-", dir=repo.git_dir)
    os.close(fd)

    entries = []
    # Write entries in git's raw-byte path order so the temporary index is
    # exactly what a native git command would produce for the same tree.
    for path in sorted(review.entries, key=index_path_bytes):
        mode, binsha = review.entries[path]
        entries.append(IndexEntry((mode, binsha, 0, path)))
    # END build sorted stage-0 entries

    review_index = IndexFile(repo, tmp_path)
    review_index.entries = {(entry.path, 0): entry for entry in entries}
    review_index.write()
    return review_index


def _index_tree_binsha(review_index: "IndexFile") -> bytes:
    """:return: Binary SHA of the tree currently represented by `review_index`."""
    # Drop any cached entries so we read the file as a hook may have rewritten
    # it via ordinary git commands.
    review_index.update()
    return review_index.write_tree().binsha


def _read_ref_sha(repo: "Repo", branch: str, loose_ref_path: str) -> str:
    """Resolve `branch` to its current hex SHA, considering packed refs."""
    try:
        with open(loose_ref_path, "rt", encoding="UTF-8") as fp:
            value = fp.read().strip()
    except OSError:
        packed_refs_path = osp.join(repo.common_dir, "packed-refs")
        try:
            with open(packed_refs_path, "rt", encoding="UTF-8") as fp:
                for line in fp:
                    line = line.strip()
                    if not line or line.startswith("#") or line.startswith("^"):
                        continue
                    sha, path = line.split(" ", 1)
                    if path == branch:
                        return sha
                # END scan packed refs
        except OSError:
            pass
        raise ValueError("Branch %r no longer exists" % branch) from None
    # END handle loose vs packed ref

    parts = value.split()
    if parts and parts[0] == "ref:":
        # We only publish direct heads; a branch should never be symbolic.
        raise ValueError("Branch %r is a symbolic reference" % branch)
    return parts[0]


def _advance_branch(repo: "Repo", branch: str, expected_base_sha: str, new_commit: "Commit") -> None:
    """Move `branch` to `new_commit` if it still equals `expected_base_sha`.

    The compare-and-swap is performed while holding the reference lock, so at
    most one concurrent publication against the same old pointer can succeed.
    The reflog (and the HEAD reflog when HEAD points at the branch) is appended
    afterwards, mirroring :meth:`Reference.set_object
    <git.refs.reference.Reference.set_object>` without rewriting the reference a
    second time outside of the lock.
    """
    from git.refs.log import RefLog
    from git.refs.reference import Reference

    ref_path = osp.join(repo.common_dir, branch)
    lock = LockedFD(ref_path)
    stream = lock.open(write=True, stream=True)
    try:
        current_sha = _read_ref_sha(repo, branch, ref_path)
        if current_sha != expected_base_sha:
            raise ValueError(
                "Branch %r no longer points to reviewed base %s (now at %s)" % (branch, expected_base_sha, current_sha)
            )
        # END compare-and-swap check
        stream.write(new_commit.hexsha.encode("ascii") + b"\n")
    except BaseException:
        lock.rollback()
        raise
    else:
        lock.commit()
    # END locked ref update: the branch now points at new_commit exactly once.

    log_message = new_commit.message
    if isinstance(log_message, bytes):
        log_message = log_message.decode(defenc)
    log_message = "commit (reviewed): %s" % log_message
    old_binsha = hex_to_bin(expected_base_sha)
    new_binsha = new_commit.binsha

    ref = Reference(repo, branch, check_path=False)
    RefLog.append_entry(repo.config_reader(), RefLog.path(ref), old_binsha, new_binsha, log_message)

    # Keep the HEAD reflog in sync when HEAD follows this branch, exactly like
    # Reference.set_object does for ordinary branch updates.
    head = repo.head
    if not head.is_detached and head.ref.path == branch:
        RefLog.append_entry(repo.config_reader(), RefLog.path(head), old_binsha, new_binsha, log_message)


def commit_reviewed(index: "IndexFile", review: StagedReview, message: str) -> Commit:
    """Publish a :class:`StagedReview` to its target branch.

    See :meth:`IndexFile.commit_reviewed
    <git.index.base.IndexFile.commit_reviewed>` for the public documentation.
    """
    repo = index.repo
    if not isinstance(review, StagedReview):
        raise ValueError("review must be a StagedReview instance created by review_staged(), got %r" % type(review))
    # END type check
    if review.repo is not repo:
        raise ValueError("The review was created in a different repository")
    # END same-repository check
    if index._file_path != index._index_path():
        raise ValueError("Publishing reviews is only supported for the default index")
    # END handle non-default index files

    review_index = _write_review_index(repo, review)
    try:
        # Hooks get their own index containing exactly the reviewed tree. The
        # default index and working tree are untouched.
        run_commit_hook("pre-commit", review_index)

        index._write_commit_editmsg(message)
        editmsg_path = index._commit_editmsg_filepath()
        try:
            run_commit_hook("commit-msg", review_index, editmsg_path)
            final_message = index._read_commit_editmsg()
        finally:
            with contextlib.suppress(OSError):
                index._remove_commit_editmsg()
        # END commit-msg handling

        current_tree_binsha = _index_tree_binsha(review_index)
        if current_tree_binsha != review.tree_binsha:
            raise ValueError("The staged tree was changed by a hook and no longer matches the reviewed version")
        # END verify hooks did not alter the reviewed content
    finally:
        with contextlib.suppress(OSError):
            os.remove(review_index.path)
    # END hook phase

    # Create the commit object without touching HEAD or any branch. Its only
    # parent is the base commit recorded at review time.
    parent = Commit(repo, hex_to_bin(review.base_sha))
    new_commit = Commit.create_from_tree(
        repo,
        _hexsha(review.tree_binsha),
        final_message,
        parent_commits=[parent],
        head=False,
    )

    _advance_branch(repo, review.branch, review.base_sha, new_commit)

    # post-commit runs only after the branch has actually been advanced. It
    # keeps using the default index, like IndexFile.commit does.
    run_commit_hook("post-commit", index)
    return new_commit
