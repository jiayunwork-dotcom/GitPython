# Copyright (C) 2024 Michael Trier (mtrier@gmail.com) and contributors
#
# This module is part of GitPython and is released under the
# 3-Clause BSD License: https://opensource.org/license/bsd-3-clause/

"""Tests for the staged-review workflow on :class:`~git.index.base.IndexFile`.

These cover :meth:`~git.index.base.IndexFile.review_staged`,
:meth:`~git.index.base.IndexFile.commit_reviewed` and the
:class:`~git.index.review.StagedReview` snapshot, including the fixture-based
parsing helpers that reuse the repository's existing ``diff_index_raw``,
``diff_change_in_type_raw`` and ``ls_tree_a`` fixtures.
"""

import io
import os
import os.path as osp
from stat import S_IFLNK
import subprocess

import pytest

from gitdb.base import IStream

from git import IndexFile, Repo, StagedReview
from git.exc import HookExecutionError
from git.index.fun import index_path_bytes
from git.index.review import _normalize_path, parse_ls_tree_entries, parse_raw_diff_lines

from test.lib import TestBase, fixture, with_rw_directory

HOOKS_SHEBANG = "#!/usr/bin/env sh\n"


def _git_quote_path(raw_path: bytes) -> bytes:
    """C-quote a raw path for ``git update-index --index-info`` input."""
    out = ['"']
    for byte in raw_path:
        if byte == ord('"'):
            out.append('\\"')
        elif byte == ord("\\"):
            out.append("\\\\")
        elif byte == ord("\n"):
            out.append("\\n")
        elif byte == ord("\t"):
            out.append("\\t")
        elif 0x20 <= byte < 0x7F:
            out.append(chr(byte))
        else:
            out.append("\\%03o" % byte)
    out.append('"')
    return "".join(out).encode("ascii")


def _stage_raw_entries(repo, entries):
    """Stage ``(raw path bytes, mode, content bytes)`` entries via git.

    Building the index with native git keeps the test independent of whether
    the filesystem can represent the non-UTF-8 names. Returns a mapping of raw
    path to the stored blob's binary SHA.
    """
    info = b""
    blob_ids = {}
    for raw_path, mode, content in entries:
        istream = repo.odb.store(IStream("blob", len(content), io.BytesIO(content)))
        blob_ids[raw_path] = istream.binsha
        info += b"%o %s 0\t%s\n" % (mode, istream.binsha.hex().encode(), _git_quote_path(raw_path))
    env = dict(os.environ)
    env["GIT_INDEX_FILE"] = osp.join(repo.git_dir, "index")
    subprocess.run(
        ["git", "-C", repo.working_tree_dir, "update-index", "--index-info"],
        input=info,
        env=env,
        check=True,
    )
    return blob_ids


def _make_hook(git_dir, name, content, make_exec=True):
    """Create an executable hook in the given git directory."""
    hooks_dir = osp.join(git_dir, "hooks")
    os.makedirs(hooks_dir, exist_ok=True)
    hp = osp.join(hooks_dir, name)
    with open(hp, "wt") as fp:
        fp.write(HOOKS_SHEBANG + content)
    if make_exec:
        os.chmod(hp, 0o744)
    return hp


def _init_repo(path):
    """Initialize a non-bare repo with identity configured and an initial commit."""
    repo = Repo.init(path)
    with repo.config_writer() as cw:
        cw.set_value("user", "name", "Tester")
        cw.set_value("user", "email", "tester@example.com")
    with open(osp.join(path, "base.txt"), "w") as fp:
        fp.write("base content\n")
    repo.index.add(["base.txt"])
    base = repo.index.commit("initial commit")
    return repo, base


class TestReviewParsing:
    """Fixture-driven tests for the raw output parsing helpers."""

    def test_parse_diff_index_raw_fixture(self):
        # A deletion: the new side (mode 000000 / null sha) is missing.
        changes = parse_raw_diff_lines(fixture("diff_index_raw"))
        assert changes == (
            (
                " ",
                (0o100644, "e69de29bb2d1d6434b8b29ae775ad8c2e48c5391"),
                None,
            ),
        )

    def test_parse_diff_change_in_type_raw_fixture(self):
        # A type change (regular file -> symlink) keeps the same path and shows
        # the mode and object ID on both sides.
        changes = parse_raw_diff_lines(fixture("diff_change_in_type_raw"))
        assert changes == (
            (
                "this",
                (0o100644, "e69de29bb2d1d6434b8b29ae775ad8c2e48c5391"),
                (0o120000, "42061c01a1c70097d1e4579f29a5adf40abdec95"),
            ),
        )

    def test_parse_rename_is_delete_plus_add(self):
        # Renames are represented as one deletion and one addition by path.
        changes = parse_raw_diff_lines(fixture("diff_rename_raw"))
        assert changes == (
            ("that", None, (0o100644, "e69de29bb2d1d6434b8b29ae775ad8c2e48c5391")),
            ("this", (0o100644, "e69de29bb2d1d6434b8b29ae775ad8c2e48c5391"), None),
        )
        # The tuple is sorted by path.
        assert [change[0] for change in changes] == sorted(change[0] for change in changes)

    def test_parse_ls_tree_a_fixture(self):
        entries = parse_ls_tree_entries(fixture("ls_tree_a"))
        assert entries == {
            "History.txt": (0o100644, "81d2c27608b352814cbe979a6acd678d30219678"),
            "Manifest.txt": (0o100644, "641972d82c6d1b51122274ae8f6a0ecdfb56ee22"),
            "README.txt": (0o100644, "8b1e02c0fb554eed2ce2ef737a68bb369d7527df"),
            "Rakefile": (0o100644, "735d7338b7cb208563aa282f0376c5c4049453a7"),
            "bin": (0o40000, "c3d07b0083f01a6e1ac969a0f32b8d06f20c62e5"),
            "lib": (0o40000, "aa06ba24b4e3f463b3c4a85469d0fb9e5b421cf8"),
            "test": (0o40000, "650fa3f0c17f1edb4ae53d8dcca4ac59d86e6c44"),
        }
        # Tree entries carry the directory mode, blobs the regular-file mode.
        assert entries["bin"][0] == 0o40000
        assert entries["Rakefile"][0] == 0o100644

    def test_normalize_path_keeps_name_characters(self):
        # Only "/" separates directories; backslash, space and newline are
        # ordinary name characters that must be preserved verbatim.
        assert _normalize_path("back\\slash") == "back\\slash"
        assert _normalize_path("with space") == "with space"
        assert _normalize_path("line\nbreak") == "line\nbreak"
        assert _normalize_path("dir/file") == "dir/file"
        # Leading and trailing slashes are trimmed, internal ones kept.
        assert _normalize_path("/dir/file/") == "dir/file"
        # Lone surrogates representing non-UTF-8 bytes survive normalization.
        tricky = b"bad\xffname".decode("utf-8", "surrogateescape")
        assert _normalize_path(tricky) == tricky


class TestStagedReview(TestBase):
    @with_rw_directory
    def test_review_captures_branch_base_and_changes(self, rw_dir):
        repo, base = _init_repo(rw_dir)
        index = repo.index
        branch = "refs/heads/" + repo.head.reference.name

        # Modify an existing file, add a new file and delete nothing yet.
        with open(osp.join(rw_dir, "base.txt"), "w") as fp:
            fp.write("staged content\n")
        with open(osp.join(rw_dir, "added.txt"), "w") as fp:
            fp.write("brand new\n")
        index.add(["base.txt", "added.txt"])

        review = index.review_staged(branch)
        assert isinstance(review, StagedReview)
        assert review.branch == branch
        assert review.base_sha == base.hexsha

        paths = [change[0] for change in review.changes]
        assert paths == sorted(paths)
        by_path = {change[0]: change for change in review.changes}
        assert by_path["added.txt"][1] is None
        assert by_path["added.txt"][2] == (
            0o100644,
            index.entries[("added.txt", 0)].hexsha,
        )
        modified = by_path["base.txt"]
        assert modified[1] == (0o100644, base.tree["base.txt"].hexsha)
        assert modified[2] == (0o100644, index.entries[("base.txt", 0)].hexsha)

        # Reviewing does not move the branch.
        assert repo.commit(branch).hexsha == base.hexsha

    @with_rw_directory
    def test_review_mode_only_change(self, rw_dir):
        repo, base = _init_repo(rw_dir)
        os.chmod(osp.join(rw_dir, "base.txt"), 0o755)
        repo.index.add(["base.txt"])

        review = repo.index.review_staged("refs/heads/" + repo.head.reference.name)
        (change,) = review.changes
        path, before, after = change
        assert path == "base.txt"
        # Same object ID, different mode.
        assert before[1] == after[1] == base.tree["base.txt"].hexsha
        assert before[0] == 0o100644
        assert after[0] == 0o100755

    @with_rw_directory
    def test_review_rename_is_delete_and_add(self, rw_dir):
        repo, _base = _init_repo(rw_dir)
        old_oid = repo.head.commit.tree["base.txt"].hexsha
        os.rename(osp.join(rw_dir, "base.txt"), osp.join(rw_dir, "renamed.txt"))
        repo.index.remove(["base.txt"])
        repo.index.add(["renamed.txt"])

        review = repo.index.review_staged("refs/heads/" + repo.head.reference.name)
        by_path = {change[0]: change for change in review.changes}
        assert by_path["base.txt"] == ("base.txt", (0o100644, old_oid), None)
        assert by_path["renamed.txt"] == (
            "renamed.txt",
            None,
            (0o100644, old_oid),
        )

    @with_rw_directory
    def test_review_is_immutable_after_further_staging(self, rw_dir):
        repo, _base = _init_repo(rw_dir)
        with open(osp.join(rw_dir, "base.txt"), "w") as fp:
            fp.write("first staged version\n")
        repo.index.add(["base.txt"])
        review = repo.index.review_staged("refs/heads/" + repo.head.reference.name)
        first_oid = review.entries["base.txt"][1]

        # Stage more changes after the review.
        with open(osp.join(rw_dir, "base.txt"), "w") as fp:
            fp.write("second staged version\n")
        repo.index.add(["base.txt"])

        # The snapshot still reports and returns the originally reviewed bytes.
        assert review.entries["base.txt"][1] == first_oid
        assert review.read_staged("base.txt") == b"first staged version\n"
        with pytest.raises(TypeError):
            review.entries["intruder"] = (0o100644, b"x" * 20)

    @with_rw_directory
    def test_read_staged_blob_and_symlink_bytes(self, rw_dir):
        repo, _base = _init_repo(rw_dir)
        with open(osp.join(rw_dir, "data.bin"), "wb") as fp:
            fp.write(b"\x00\x01\x02 raw")
        os.symlink("data.bin", osp.join(rw_dir, "link"))
        repo.index.add(["data.bin", "link"])
        review = repo.index.review_staged("refs/heads/" + repo.head.reference.name)

        assert review.read_staged("data.bin") == b"\x00\x01\x02 raw"
        # Symlinks return the raw bytes of the stored target text.
        assert review.read_staged("link") == b"data.bin"
        assert review.entries["link"][0] == S_IFLNK

    @with_rw_directory
    def test_read_staged_missing_directory_and_submodule_errors(self, rw_dir):
        repo, _base = _init_repo(rw_dir)
        os.makedirs(osp.join(rw_dir, "subdir"))
        with open(osp.join(rw_dir, "subdir", "nested.txt"), "w") as fp:
            fp.write("nested\n")
        repo.index.add(["subdir/nested.txt"])
        review = repo.index.review_staged("refs/heads/" + repo.head.reference.name)

        with pytest.raises(KeyError):
            review.read_staged("does-not-exist")
        with pytest.raises(ValueError):
            review.read_staged("subdir")

    @with_rw_directory
    def test_invalid_branch_raises_value_error(self, rw_dir):
        repo, _base = _init_repo(rw_dir)
        for bad in ("master", "refs/tags/v1", "refs/heads/missing-branch", "", 42):
            with pytest.raises(ValueError):
                repo.index.review_staged(bad)

    @with_rw_directory
    def test_non_default_index_raises_value_error(self, rw_dir):
        repo, _base = _init_repo(rw_dir)
        custom = IndexFile(repo, osp.join(repo.git_dir, "custom-index"))
        with pytest.raises(ValueError):
            custom.review_staged("refs/heads/" + repo.head.reference.name)

    @with_rw_directory
    def test_bare_repo_raises_value_error(self, rw_dir):
        repo, _base = _init_repo(rw_dir)
        bare_dir = osp.join(rw_dir, "bare.git")
        bare = repo.clone(bare_dir, bare=True)
        with pytest.raises(ValueError):
            bare.index.review_staged("refs/heads/" + repo.head.reference.name)

    @with_rw_directory
    def test_merge_in_progress_raises_value_error(self, rw_dir):
        repo, base = _init_repo(rw_dir)
        with open(osp.join(repo.common_dir, "MERGE_HEAD"), "w") as fp:
            fp.write(base.hexsha + "\n")
        with pytest.raises(ValueError):
            repo.index.review_staged("refs/heads/" + repo.head.reference.name)

    @with_rw_directory
    def test_review_non_utf8_and_special_paths(self, rw_dir):
        repo, base = _init_repo(rw_dir)
        branch = "refs/heads/" + repo.head.reference.name

        # An invalid UTF-8 byte, a backslash (an ordinary name character on
        # Linux, not a separator), a space, a newline and a slash-separated
        # directory with another invalid byte.
        raw_entries = [
            (b"bad\xffname", 0o100644, b"bad byte\n"),
            (b"back\\slash", 0o100644, b"backslash\n"),
            (b"with space", 0o100644, b"space\n"),
            (b"line\nbreak", 0o100644, b"newline\n"),
            (b"dir/nested\xff", 0o100644, b"nested bad byte\n"),
            (b"link\xff", S_IFLNK, b"back\\slash"),
        ]
        blob_ids = _stage_raw_entries(repo, raw_entries)

        index = repo.index
        review = index.review_staged(branch)

        # changes stay sorted by path in git's raw-byte order.
        change_paths = [change[0] for change in review.changes]
        assert change_paths == sorted(change_paths, key=index_path_bytes)

        # Every tricky name is separately reachable and returns reviewed bytes.
        for raw_path, mode, content in raw_entries:
            str_path = raw_path.decode("utf-8", "surrogateescape")
            assert review.entries[str_path] == (mode, blob_ids[raw_path])
            assert review.read_staged(str_path) == content
        # END each name round-trips through the review

        # A backslash is never treated as a directory separator.
        assert "back/slash" not in review.entries
        with pytest.raises(KeyError):
            review.read_staged("back/slash")

        # The reviewed tree is exactly what git writes for the same index.
        git_tree = subprocess.run(
            ["git", "-C", rw_dir, "write-tree"], capture_output=True, text=True, check=True
        ).stdout.strip()
        assert review.tree_binsha.hex() == git_tree

        # tree[path] reads files and directories, including tricky names.
        tree = index.write_tree()
        assert tree["back\\slash"].data_stream.read() == b"backslash\n"
        assert tree["dir"]["nested\udcff"].data_stream.read() == b"nested bad byte\n"
        assert tree["dir/nested\udcff"].data_stream.read() == b"nested bad byte\n"

    @with_rw_directory
    def test_review_stays_readable_after_restaging_special_paths(self, rw_dir):
        repo, _base = _init_repo(rw_dir)
        branch = "refs/heads/" + repo.head.reference.name
        _stage_raw_entries(repo, [(b"bad\xffname", 0o100644, b"first\n")])
        index = repo.index
        review = index.review_staged(branch)
        first_oid = review.entries["bad\udcffname"][1]

        # Re-stage different bytes under the same tricky name after reviewing.
        _stage_raw_entries(repo, [(b"bad\xffname", 0o100644, b"second\n")])
        index.update()
        assert review.entries["bad\udcffname"][1] == first_oid
        assert review.read_staged("bad\udcffname") == b"first\n"


class TestCommitReviewed(TestBase):
    @with_rw_directory
    def test_publish_creates_commit_with_reviewed_tree(self, rw_dir):
        repo, base = _init_repo(rw_dir)
        branch_name = repo.head.reference.name
        branch = "refs/heads/" + branch_name
        with open(osp.join(rw_dir, "base.txt"), "w") as fp:
            fp.write("reviewed version\n")
        repo.index.add(["base.txt"])
        review = repo.index.review_staged(branch)

        # Keep staging after the review; publication must ignore these edits.
        with open(osp.join(rw_dir, "base.txt"), "w") as fp:
            fp.write("post review version\n")
        repo.index.add(["base.txt"])
        post_review_oid = repo.index.entries[("base.txt", 0)].hexsha

        commit = repo.index.commit_reviewed(review, "publish it")
        assert commit.hexsha == repo.commit(branch).hexsha
        assert [parent.hexsha for parent in commit.parents] == [base.hexsha]
        assert commit.tree.hexsha == review.tree_binsha.hex()
        # Re-parse through the branch so the root tree carries its empty path
        # (a freshly rev-parsed tree leaves its path unset).
        published_tree = repo.commit(branch).tree
        assert published_tree["base.txt"].hexsha == review.entries["base.txt"][1].hex()

        # Default index and working tree were left untouched.
        assert repo.index.entries[("base.txt", 0)].hexsha == post_review_oid
        assert open(osp.join(rw_dir, "base.txt")).read() == "post review version\n"

        # A second publication of the same review fails: the branch moved.
        with pytest.raises(ValueError):
            repo.index.commit_reviewed(review, "stale")

    @with_rw_directory
    def test_commit_reviewed_rejects_foreign_and_typed_wrong_review(self, rw_dir):
        repo, _base = _init_repo(rw_dir)
        with pytest.raises(ValueError):
            repo.index.commit_reviewed(("not", "a", "review"), "msg")

        other_dir = osp.join(rw_dir, "other")
        os.makedirs(other_dir)
        other = Repo.init(other_dir)
        with other.config_writer() as cw:
            cw.set_value("user", "name", "T")
            cw.set_value("user", "email", "t@e.com")
        with open(osp.join(other_dir, "f"), "w") as fp:
            fp.write("x")
        other.index.add(["f"])
        other.index.commit("init")
        foreign = other.index.review_staged("refs/heads/" + other.head.reference.name)
        with pytest.raises(ValueError):
            repo.index.commit_reviewed(foreign, "msg")

    @with_rw_directory
    def test_hooks_run_in_order_on_private_index(self, rw_dir):
        repo, _base = _init_repo(rw_dir)
        git_dir = repo.git_dir
        with open(osp.join(rw_dir, "base.txt"), "w") as fp:
            fp.write("hooked content\n")
        repo.index.add(["base.txt"])
        review = repo.index.review_staged("refs/heads/" + repo.head.reference.name)

        _make_hook(
            git_dir,
            "pre-commit",
            (
                'echo "$GIT_INDEX_FILE" > "%s/index-path.txt"\n'
                'git write-tree > "%s/review-tree.txt"\n'
                'test "$GIT_INDEX_FILE" != "%s/index"\n'
            )
            % (git_dir, git_dir, git_dir),
        )
        _make_hook(git_dir, "commit-msg", 'printf " [from-hook]" >> "$1"\n')
        _make_hook(git_dir, "post-commit", 'echo done > "%s/post.txt"\n' % git_dir)

        commit = repo.index.commit_reviewed(review, "plain message")
        assert commit.message == "plain message [from-hook]"
        # The pre-commit hook saw a private index whose tree is the reviewed one.
        assert open(osp.join(git_dir, "review-tree.txt")).read().strip() == review.tree_binsha.hex()
        assert open(osp.join(git_dir, "index-path.txt")).read().strip() != osp.join(git_dir, "index")
        # post-commit only runs after the branch advanced.
        assert osp.isfile(osp.join(git_dir, "post.txt"))
        # The temporary review index was cleaned up.
        assert not osp.exists(open(osp.join(git_dir, "index-path.txt")).read().strip())

    @with_rw_directory
    def test_failing_hook_aborts_publication(self, rw_dir):
        repo, base = _init_repo(rw_dir)
        with open(osp.join(rw_dir, "base.txt"), "w") as fp:
            fp.write("will not publish\n")
        repo.index.add(["base.txt"])
        review = repo.index.review_staged("refs/heads/" + repo.head.reference.name)
        hp = _make_hook(git_dir=repo.git_dir, name="pre-commit", content="exit 1\n")

        with pytest.raises(HookExecutionError) as exc_info:
            repo.index.commit_reviewed(review, "never")
        assert exc_info.value.command == [hp]
        assert repo.commit("refs/heads/" + repo.head.reference.name).hexsha == base.hexsha
        assert not osp.isfile(osp.join(repo.git_dir, "post.txt"))

    @with_rw_directory
    def test_hook_modifying_index_raises_value_error(self, rw_dir):
        repo, base = _init_repo(rw_dir)
        with open(osp.join(rw_dir, "base.txt"), "w") as fp:
            fp.write("reviewed\n")
        repo.index.add(["base.txt"])
        review = repo.index.review_staged("refs/heads/" + repo.head.reference.name)
        _make_hook(
            repo.git_dir,
            "pre-commit",
            "echo extra > extra.txt && git add extra.txt\n",
        )

        with pytest.raises(ValueError):
            repo.index.commit_reviewed(review, "mutated")
        # Nothing was published and the default index does not contain the hook's file.
        assert repo.commit("refs/heads/" + repo.head.reference.name).hexsha == base.hexsha
        assert ("extra.txt", 0) not in repo.index.entries

    @with_rw_directory
    def test_concurrent_publication_only_one_wins(self, rw_dir):
        repo, base = _init_repo(rw_dir)
        with open(osp.join(rw_dir, "base.txt"), "w") as fp:
            fp.write("shared staged content\n")
        repo.index.add(["base.txt"])
        branch = "refs/heads/" + repo.head.reference.name

        first_index = IndexFile(repo)
        second_index = IndexFile(repo)
        first_review = first_index.review_staged(branch)
        second_review = second_index.review_staged(branch)
        assert first_review.base_sha == second_review.base_sha == base.hexsha

        winner = first_index.commit_reviewed(first_review, "first commit")
        with pytest.raises(ValueError):
            second_index.commit_reviewed(second_review, "losing commit")
        assert repo.commit(branch).hexsha == winner.hexsha

    @with_rw_directory
    def test_reviewed_commit_works_for_submodule_gitlink(self, rw_dir):
        # A gitlink entry (submodule) must survive the review/publish cycle even
        # though read_staged refuses to read it as a blob.
        repo, _base = _init_repo(rw_dir)
        sub_dir = osp.join(rw_dir, "upstream")
        os.makedirs(sub_dir)
        sub = Repo.init(sub_dir)
        with sub.config_writer() as cw:
            cw.set_value("user", "name", "T")
            cw.set_value("user", "email", "t@e.com")
        with open(osp.join(sub_dir, "sub-file"), "w") as fp:
            fp.write("sub\n")
        sub.index.add(["sub-file"])
        sub_commit = sub.index.commit("sub initial")

        subprocess.run(
            ["git", "-C", rw_dir, "-c", "protocol.file.allow=always", "submodule", "add", sub_dir, "vendor"],
            check=True,
            stdout=subprocess.DEVNULL,
        )
        review = repo.index.review_staged("refs/heads/" + repo.head.reference.name)
        assert review.entries["vendor"][0] == 0o160000
        with pytest.raises(ValueError):
            review.read_staged("vendor")

        repo.index.commit_reviewed(review, "add submodule")
        published_tree = repo.commit("refs/heads/" + repo.head.reference.name).tree
        assert published_tree["vendor"].hexsha == sub_commit.hexsha

    @with_rw_directory
    def test_publication_appends_branch_and_head_reflog(self, rw_dir):
        repo, base = _init_repo(rw_dir)
        branch = "refs/heads/" + repo.head.reference.name
        with open(osp.join(rw_dir, "base.txt"), "w") as fp:
            fp.write("logged\n")
        repo.index.add(["base.txt"])
        review = repo.index.review_staged(branch)
        commit = repo.index.commit_reviewed(review, "reflogged")

        head_log = repo.head.log()
        assert head_log[-1].oldhexsha == base.hexsha
        assert head_log[-1].newhexsha == commit.hexsha
        assert head_log[-1].message.startswith("commit (reviewed): reflogged")
        # The loose reference contains exactly the new commit SHA.
        assert open(osp.join(repo.common_dir, branch)).read().strip() == commit.hexsha

    @with_rw_directory
    def test_publish_non_checked_out_branch_leaves_head_untouched(self, rw_dir):
        repo, base = _init_repo(rw_dir)
        other = repo.create_head("other", base)
        with open(osp.join(rw_dir, "base.txt"), "w") as fp:
            fp.write("on other\n")
        repo.index.add(["base.txt"])
        review = repo.index.review_staged("refs/heads/other")

        head_tip = repo.head.commit.hexsha
        head_log_len = len(repo.head.log())
        commit = repo.index.commit_reviewed(review, "other only")
        assert repo.commit("refs/heads/other").hexsha == commit.hexsha
        # Neither HEAD nor its reflog were changed.
        assert repo.head.commit.hexsha == head_tip
        assert len(repo.head.log()) == head_log_len
        # But the branch reflog was updated.
        other_log = other.log()
        assert other_log[-1].oldhexsha == base.hexsha
        assert other_log[-1].newhexsha == commit.hexsha

    @with_rw_directory
    def test_empty_staged_tree_publishes_as_empty_tree(self, rw_dir):
        repo, _base = _init_repo(rw_dir)
        branch = "refs/heads/" + repo.head.reference.name
        # Remove everything from the stage, leaving an empty reviewed tree.
        repo.index.remove(["base.txt"])
        review = repo.index.review_staged(branch)
        assert review.entries == {}
        (change,) = review.changes
        assert change[0] == "base.txt"
        assert change[2] is None

        commit = repo.index.commit_reviewed(review, "empty tree")
        assert len(commit.tree) == 0
        assert repo.commit(branch).hexsha == commit.hexsha

    @with_rw_directory
    def test_publish_special_paths_with_inspecting_hook(self, rw_dir):
        repo, base = _init_repo(rw_dir)
        git_dir = repo.git_dir
        branch = "refs/heads/" + repo.head.reference.name
        raw_entries = [
            (b"bad\xffname", 0o100644, b"bad byte\n"),
            (b"back\\slash", 0o100644, b"backslash\n"),
            (b"dir/nested\xff", 0o100644, b"nested\n"),
            (b"link\xff", S_IFLNK, b"back\\slash"),
        ]
        _stage_raw_entries(repo, raw_entries)
        index = repo.index
        review = index.review_staged(branch)

        # The hook inspects its private index and must see the reviewed tree.
        _make_hook(
            git_dir,
            "pre-commit",
            'test "$(git write-tree)" = "%s"\n' % review.tree_binsha.hex(),
        )
        commit = index.commit_reviewed(review=review, message="special names")
        assert commit.tree.hexsha == review.tree_binsha.hex()
        assert [parent.hexsha for parent in commit.parents] == [base.hexsha]

        # Native git lists every raw name in the published tree.
        listed = subprocess.run(
            ["git", "-C", rw_dir, "ls-tree", "-r", "-z", branch], capture_output=True, check=True
        ).stdout
        listed_paths = {record.split(b"\t", 1)[1] for record in listed.split(b"\0") if record}
        for raw_path, _mode, _content in raw_entries:
            assert raw_path in listed_paths

        # The default index still contains the staged tricky names.
        for raw_path, _mode, _content in raw_entries:
            assert (raw_path.decode("utf-8", "surrogateescape"), 0) in index.entries

    @with_rw_directory
    def test_hook_modifying_special_path_tree_raises_value_error(self, rw_dir):
        repo, base = _init_repo(rw_dir)
        branch = "refs/heads/" + repo.head.reference.name
        _stage_raw_entries(repo, [(b"bad\xffname", 0o100644, b"bad byte\n")])
        index = repo.index
        review = index.review_staged(branch)
        _make_hook(
            repo.git_dir,
            "pre-commit",
            "echo extra > extra.txt && git add extra.txt\n",
        )

        with pytest.raises(ValueError):
            index.commit_reviewed(review=review, message="mutated")
        assert repo.commit(branch).hexsha == base.hexsha
        assert ("extra.txt", 0) not in index.entries
