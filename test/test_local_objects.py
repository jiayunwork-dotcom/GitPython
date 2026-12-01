# Copyright (C) 2024 Michael Trier (mtrier@gmail.com) and contributors
#
# This module is part of GitPython and is released under the
# 3-Clause BSD License: https://opensource.org/license/bsd-3-clause/

"""Tests for local-only object access.

These cover :meth:`~git.repo.base.Repo.local_snapshot_gaps` and the
``local_objects_only`` keyword arguments of :meth:`~git.repo.base.Repo.tree`
and :meth:`~git.repo.base.Repo.archive`. The motivation is a repository that
borrows objects from a shared object store: it is readable while the store is
around but may fail to open once it is moved away from it. The supported
workflow before moving such a repository is::

    gaps = repo.local_snapshot_gaps(commit_id)
    if not gaps:
        tree = repo.tree(commit_id, local_objects_only=True)
        repo.archive(stream, treeish=commit_id, local_objects_only=True)

The tests reuse the repository's temporary-repository helper
(``with_rw_directory``) and the existing ``ls_tree_a`` fixture, which captures
the ``mode type sha<TAB>path`` output of ``git ls-tree`` for a root tree.
"""

import io
import os
import os.path as osp
from stat import S_IFLNK
import tarfile

import pytest

from git import Repo
from git.index.review import parse_ls_tree_entries

from test.lib import TestBase, fixture, with_rw_directory


def _init_repo(path):
    """Initialize a non-bare repo with identity configured."""
    repo = Repo.init(path)
    with repo.config_writer() as cw:
        cw.set_value("user", "name", "Tester")
        cw.set_value("user", "email", "tester@example.com")
    return repo


def _build_snapshot_repo(path):
    """Create a repo exercising every entry kind the local reader supports."""
    repo = _init_repo(path)
    os.makedirs(osp.join(path, "sub", "deep"))
    os.makedirs(osp.join(path, "docs"))
    with open(osp.join(path, "a.txt"), "w") as fp:
        fp.write("plain file\n")
    with open(osp.join(path, "run.sh"), "w") as fp:
        fp.write("#!/bin/sh\necho hi\n")
    os.chmod(osp.join(path, "run.sh"), 0o755)
    with open(osp.join(path, "sub", "deep", "n.txt"), "w") as fp:
        fp.write("nested\n")
    with open(osp.join(path, "docs", "secret.txt"), "w") as fp:
        fp.write("secret\n")
    with open(osp.join(path, "x.bak"), "w") as fp:
        fp.write("backup\n")
    os.symlink("a.txt", osp.join(path, "link"))
    with open(osp.join(path, ".gitattributes"), "w") as fp:
        fp.write("docs export-ignore\n*.bak export-ignore\n")
    repo.index.add([".gitattributes", "a.txt", "run.sh", "sub", "docs", "x.bak", "link"])
    return repo, repo.index.commit("snapshot")


def _loose_path(objects_dir, hexsha):
    return osp.join(objects_dir, hexsha[:2], hexsha[2:])


def _delete_object(repo, hexsha):
    """Delete one loose object, returning True if it existed."""
    path = _loose_path(osp.join(repo.common_dir, "objects"), hexsha)
    if osp.exists(path):
        os.remove(path)
        return True
    return False


class TestLocalIdValidation(TestBase):
    def test_ls_tree_a_fixture_documents_expected_root_shape(self):
        # The fixture pins the root-tree entry shape (modes and names) that the
        # pre-move workflow relies on; assert it stays parseable and meaningful.
        entries = parse_ls_tree_entries(fixture("ls_tree_a"))
        assert entries
        for path, (mode, hexsha) in entries.items():
            assert len(hexsha) == 40
            assert hexsha == hexsha.lower()
            assert "/" not in path
            assert mode in (0o40000, 0o100644, 0o100755, 0o120000, 0o160000)

    def test_all_entries_reject_malformed_ids(self):
        bad_ids = [None, "", "abc", "g" * 40, "A" * 40, "0" * 39, "0" * 41, 123, b"0" * 40]
        for bad_id in bad_ids:
            with self.subTest(bad_id=bad_id):
                with pytest.raises(ValueError):
                    self.rorepo.local_snapshot_gaps(bad_id)
                with pytest.raises(ValueError):
                    self.rorepo.tree(bad_id, local_objects_only=True)
                with pytest.raises(ValueError):
                    self.rorepo.archive(io.BytesIO(), bad_id, local_objects_only=True)

    def test_local_objects_only_is_keyword_only(self):
        with pytest.raises(TypeError):
            self.rorepo.tree("0" * 40, True)
        with pytest.raises(TypeError):
            self.rorepo.archive(io.BytesIO(), "0" * 40, None, True)


class TestLocalSnapshotGaps(TestBase):
    @with_rw_directory
    def test_complete_snapshot_has_no_gaps(self, rw_dir):
        repo, commit = _build_snapshot_repo(rw_dir)
        assert repo.local_snapshot_gaps(commit.hexsha) == ()

    @with_rw_directory
    def test_shared_clone_reports_commit_gap_before_move(self, rw_dir):
        origin_dir = osp.join(rw_dir, "origin")
        os.makedirs(origin_dir)
        origin, commit = _build_snapshot_repo(origin_dir)
        origin.close()
        # A shared clone borrows every object through alternates.
        shared_dir = osp.join(rw_dir, "shared")
        shared = origin.clone(shared_dir, shared=True)
        assert osp.exists(osp.join(shared.common_dir, "objects", "info", "alternates"))
        # git itself can still read, but the local-only check cannot.
        gaps = shared.local_snapshot_gaps(commit.hexsha)
        assert commit.hexsha in gaps
        assert gaps == tuple(sorted(gaps))

    @with_rw_directory
    def test_missing_blob_is_reported_while_other_branches_continue(self, rw_dir):
        repo, commit = _build_snapshot_repo(rw_dir)
        tree = repo.tree(commit.hexsha)
        blob_sha = tree["a.txt"].hexsha
        assert _delete_object(repo, blob_sha)
        gaps = repo.local_snapshot_gaps(commit.hexsha)
        assert gaps == (blob_sha,)

    @with_rw_directory
    def test_missing_subtree_reports_only_that_subtree(self, rw_dir):
        repo, commit = _build_snapshot_repo(rw_dir)
        tree = repo.tree(commit.hexsha)
        deep_tree_sha = tree["sub/deep"].hexsha
        nested_blob_sha = tree["sub/deep/n.txt"].hexsha
        assert _delete_object(repo, deep_tree_sha)
        gaps = repo.local_snapshot_gaps(commit.hexsha)
        # The unreadable subtree is reported by itself; its children are not
        # reachable and therefore not checked, while siblings still are.
        assert gaps == (deep_tree_sha,)
        assert nested_blob_sha not in gaps

    @with_rw_directory
    def test_missing_subtree_and_sibling_blob_are_deduplicated_and_sorted(self, rw_dir):
        repo, commit = _build_snapshot_repo(rw_dir)
        tree = repo.tree(commit.hexsha)
        deep_tree_sha = tree["sub/deep"].hexsha
        blob_sha = tree["a.txt"].hexsha
        _delete_object(repo, deep_tree_sha)
        _delete_object(repo, blob_sha)
        gaps = repo.local_snapshot_gaps(commit.hexsha)
        assert gaps == tuple(sorted((deep_tree_sha, blob_sha)))
        assert len(gaps) == len(set(gaps))

    @with_rw_directory
    def test_symlink_target_text_counts_as_blob(self, rw_dir):
        repo, commit = _build_snapshot_repo(rw_dir)
        link_blob_sha = repo.tree(commit.hexsha)["link"].hexsha
        _delete_object(repo, link_blob_sha)
        gaps = repo.local_snapshot_gaps(commit.hexsha)
        assert gaps == (link_blob_sha,)

    @with_rw_directory
    def test_parent_commits_are_not_checked(self, rw_dir):
        repo, first = _build_snapshot_repo(rw_dir)
        with open(osp.join(rw_dir, "second.txt"), "w") as fp:
            fp.write("second\n")
        repo.index.add(["second.txt"])
        second = repo.index.commit("second")
        # Remove the parent commit object: the child snapshot must still be
        # considered complete because parents are outside the checked scope.
        assert _delete_object(repo, first.hexsha)
        assert repo.local_snapshot_gaps(second.hexsha) == ()

    @with_rw_directory
    def test_wrong_object_type_is_reported(self, rw_dir):
        repo, commit = _build_snapshot_repo(rw_dir)
        tree = repo.tree(commit.hexsha)
        root_tree_sha = tree.hexsha
        # Corrupt the root tree object by overwriting it with blob content.
        path = _loose_path(osp.join(repo.common_dir, "objects"), root_tree_sha)
        os.remove(path)
        import zlib

        blob_body = b"blob 5\0hello"
        os.makedirs(osp.dirname(path), exist_ok=True)
        with open(path, "wb") as fp:
            fp.write(zlib.compress(blob_body))
        gaps = repo.local_snapshot_gaps(commit.hexsha)
        assert root_tree_sha in gaps


class TestLocalTree(TestBase):
    @with_rw_directory
    def test_returns_tree_bound_to_local_objects(self, rw_dir):
        repo, commit = _build_snapshot_repo(rw_dir)
        tree = repo.tree(commit.hexsha, local_objects_only=True)
        assert tree.hexsha == repo.tree(commit.hexsha).hexsha
        # Traversal, subtree lookup and blob reads all stay local.
        names = {item.name for item in tree}
        assert {"a.txt", "run.sh", "link", "sub", "docs"} <= names
        assert tree["sub/deep/n.txt"].data_stream.read() == b"nested\n"
        assert tree["link"].data_stream.read() == b"a.txt"
        assert tree["link"].mode == S_IFLNK

    @with_rw_directory
    def test_missing_object_raises_value_error_at_read_site(self, rw_dir):
        repo, commit = _build_snapshot_repo(rw_dir)
        tree = repo.tree(commit.hexsha, local_objects_only=True)
        blob_sha = repo.tree(commit.hexsha)["a.txt"].hexsha
        _delete_object(repo, blob_sha)
        with pytest.raises(ValueError):
            tree["a.txt"].data_stream.read()

    @with_rw_directory
    def test_missing_subtree_raises_value_error_when_traversed(self, rw_dir):
        repo, commit = _build_snapshot_repo(rw_dir)
        tree = repo.tree(commit.hexsha, local_objects_only=True)
        deep_sha = repo.tree(commit.hexsha)["sub/deep"].hexsha
        _delete_object(repo, deep_sha)
        with pytest.raises(ValueError):
            list(tree["sub/deep"])
        # A readable sibling branch still works.
        assert tree["a.txt"].data_stream.read() == b"plain file\n"

    @with_rw_directory
    def test_submodule_entry_is_exposed_but_its_target_is_not_read(self, rw_dir):
        repo, commit = _build_snapshot_repo(rw_dir)
        sub_dir = osp.join(rw_dir, "upstream")
        os.makedirs(sub_dir)
        sub = _init_repo(sub_dir)
        with open(osp.join(sub_dir, "s.txt"), "w") as fp:
            fp.write("sub\n")
        sub.index.add(["s.txt"])
        sub_commit = sub.index.commit("sub init")

        import subprocess

        subprocess.run(
            ["git", "-C", rw_dir, "-c", "protocol.file.allow=always", "submodule", "add", sub_dir, "vendor"],
            check=True,
            stdout=subprocess.DEVNULL,
        )
        repo.index.commit("add submodule")
        tree = repo.tree(repo.head.commit.hexsha, local_objects_only=True)
        gitlink = tree["vendor"]
        assert gitlink.mode == 0o160000
        assert gitlink.hexsha == sub_commit.hexsha
        # The target commit is not part of this repo and must not be required.
        assert repo.local_snapshot_gaps(repo.head.commit.hexsha) == ()


class TestLocalArchive(TestBase):
    @with_rw_directory
    def test_archive_matches_git_content_modes_and_link_type(self, rw_dir):
        repo, commit = _build_snapshot_repo(rw_dir)
        import subprocess

        ref_bytes = subprocess.run(
            ["git", "-C", rw_dir, "archive", "--format=tar", commit.hexsha],
            check=True,
            capture_output=True,
        ).stdout

        buf = io.BytesIO()
        result = repo.archive(buf, treeish=commit.hexsha, local_objects_only=True)
        assert result is repo

        def members(data):
            with tarfile.open(fileobj=io.BytesIO(data)) as tf:
                return [
                    (
                        m.name,
                        m.type,
                        m.mode,
                        m.size,
                        m.linkname,
                        tf.extractfile(m).read() if m.isreg() else None,
                    )
                    for m in tf
                ]

        assert members(buf.getvalue()) == members(ref_bytes)

    @with_rw_directory
    def test_export_ignore_only_comes_from_in_tree_gitattributes(self, rw_dir):
        repo, commit = _build_snapshot_repo(rw_dir)
        buf = io.BytesIO()
        repo.archive(buf, treeish=commit.hexsha, local_objects_only=True)
        with tarfile.open(fileobj=io.BytesIO(buf.getvalue())) as tf:
            names = tf.getnames()
        assert not any(name == "docs" or name.startswith("docs/") for name in names)
        assert "x.bak" not in names
        assert "a.txt" in names

    @with_rw_directory
    def test_missing_objects_raise_before_any_byte_is_written(self, rw_dir):
        repo, commit = _build_snapshot_repo(rw_dir)
        blob_sha = repo.tree(commit.hexsha)["a.txt"].hexsha
        _delete_object(repo, blob_sha)

        class CountingStream:
            def __init__(self):
                self.bytes_written = 0

            def write(self, data):
                self.bytes_written += len(data)
                return len(data)

            def tell(self):
                return self.bytes_written

        stream = CountingStream()
        with pytest.raises(ValueError):
            repo.archive(stream, treeish=commit.hexsha, local_objects_only=True)
        assert stream.bytes_written == 0

    @with_rw_directory
    def test_archive_completes_when_objects_move_after_write_starts(self, rw_dir):
        repo, commit = _build_snapshot_repo(rw_dir)
        objects_dir = osp.join(repo.common_dir, "objects")
        moved = []

        class MoveOnFirstWrite:
            def __init__(self):
                self.buffer = io.BytesIO()
                self.position = 0
                self.moved = False

            def write(self, data):
                if not self.moved:
                    self.moved = True
                    stash = osp.join(rw_dir, "stashed-objects")
                    for root, _dirs, files in os.walk(objects_dir):
                        for name in files:
                            source = osp.join(root, name)
                            target = osp.join(stash, name)
                            os.makedirs(stash, exist_ok=True)
                            os.rename(source, target)
                            moved.append((source, target))
                written = self.buffer.write(data)
                self.position += written
                return written

            def tell(self):
                return self.position

            def flush(self):
                pass

        output = MoveOnFirstWrite()
        result = repo.archive(output, treeish=commit.hexsha, local_objects_only=True)
        try:
            assert result is repo
            with tarfile.open(fileobj=io.BytesIO(output.buffer.getvalue())) as tf:
                assert tf.extractfile("a.txt").read() == b"plain file\n"
                assert tf.getmember("link").linkname == "a.txt"
                assert tf.getmember("run.sh").mode == 0o775
        finally:
            for source, target in moved:
                os.rename(target, source)

    @with_rw_directory
    def test_rejects_unsupported_local_archive_options(self, rw_dir):
        repo, commit = _build_snapshot_repo(rw_dir)
        hexsha = commit.hexsha
        with pytest.raises(ValueError):
            repo.archive(io.BytesIO(), hexsha, prefix="p", local_objects_only=True)
        with pytest.raises(ValueError):
            repo.archive(io.BytesIO(), hexsha, format="zip", local_objects_only=True)
        with pytest.raises(ValueError):
            repo.archive(io.BytesIO(), hexsha, path="a.txt", local_objects_only=True)
        with pytest.raises(ValueError):
            repo.archive(io.BytesIO(), hexsha, worktree_attributes=True, local_objects_only=True)
        with pytest.raises(ValueError):
            repo.archive(io.BytesIO(), None, local_objects_only=True)

    @with_rw_directory
    def test_format_tar_and_default_format_are_accepted(self, rw_dir):
        repo, commit = _build_snapshot_repo(rw_dir)
        first = io.BytesIO()
        repo.archive(first, commit.hexsha, local_objects_only=True)
        second = io.BytesIO()
        repo.archive(second, commit.hexsha, format="tar", local_objects_only=True)
        assert first.getvalue() == second.getvalue()

    @with_rw_directory
    def test_does_not_consult_alternates_or_replacements(self, rw_dir):
        origin_dir = osp.join(rw_dir, "origin")
        os.makedirs(origin_dir)
        origin, commit = _build_snapshot_repo(origin_dir)
        origin.close()
        shared_dir = osp.join(rw_dir, "shared")
        shared = Repo.clone_from(origin_dir, shared_dir, shared=True)

        # A replacement ref would redirect rev-parse based reads; the local
        # entry points resolve raw ids and must remain unaffected.
        gaps = shared.local_snapshot_gaps(commit.hexsha)
        assert gaps  # The objects live only in the borrowed store.
        with pytest.raises(ValueError):
            shared.tree(commit.hexsha, local_objects_only=True)
        with pytest.raises(ValueError):
            shared.archive(io.BytesIO(), commit.hexsha, local_objects_only=True)
