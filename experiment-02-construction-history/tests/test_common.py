import hashlib
import json

import pytest

from exp02 import common
from exp02.common import (
    EXP_DIR,
    JsonlAppender,
    create_json,
    create_jsonl,
    data_dir,
    hashed_seed,
    runs_dir,
    sha256_file,
    sha256_text,
)


def test_seed_matches_contract_and_is_deterministic():
    parts = ("split", "1234", 5)
    expected = int.from_bytes(hashlib.sha256(b"exp02-pilot-v1|split|1234|5").digest()[:4], "big") & 0x7FFFFFFF
    assert hashed_seed(*parts) == expected == hashed_seed(*parts)
    assert 0 <= hashed_seed(*parts) < 2**31
    assert hashed_seed("split", "1234") != hashed_seed("split", "1235")


def test_hashes_and_paths(tmp_path):
    path = tmp_path / "utf8.txt"
    path.write_text("a\N{SNOWMAN}\n", encoding="utf-8")
    assert sha256_text("a\N{SNOWMAN}\n") == sha256_file(path)
    assert data_dir("problems") == EXP_DIR / "data" / "problems"
    assert runs_dir("example") == EXP_DIR / "runs" / "example"


@pytest.mark.parametrize("writer,value", [(create_json, {"snow": "\N{SNOWMAN}"}), (create_jsonl, [{"n": 1}, {"n": 2}])])
def test_create_only_writers_refuse_overwrite(tmp_path, writer, value):
    path = tmp_path / "nested" / "out.json"
    writer(path, value)
    original = path.read_bytes()
    with pytest.raises(FileExistsError):
        writer(path, value)
    assert path.read_bytes() == original


def test_jsonl_appender_resume(tmp_path):
    path = tmp_path / "progress.jsonl"
    with JsonlAppender(path) as output:
        assert output.append({"key": "a", "value": 1})
        assert not output.append({"key": "a", "value": 2})
        assert output.finished_keys == {"a"}
    with pytest.raises(FileExistsError):
        JsonlAppender(path)
    with JsonlAppender(path, resume=True) as output:
        assert output.finished_keys == {"a"}
        assert not output.append({"key": "a", "value": 99})
        assert output.append({"key": "b", "value": 3})
    assert [json.loads(line) for line in path.read_text().splitlines()] == [
        {"key": "a", "value": 1}, {"key": "b", "value": 3}
    ]


def test_jsonl_appender_compound_keys_and_missing_newline(tmp_path):
    path = tmp_path / "progress.jsonl"
    path.write_text('{"problem_id":"a","round":0}', encoding="utf-8")
    key = lambda row: (row["problem_id"], row["round"])
    with JsonlAppender(path, resume=True, key=key) as output:
        assert output.finished_keys == {("a", 0)}
        assert output.append({"problem_id": "a", "round": 1})
    assert len(path.read_text().splitlines()) == 2


@pytest.mark.parametrize("contents", [
    b'{"key":"a"}\n{"key":\n',
    b'{"key":\n{"key":"b"}\n',
    b'{"key":"a"}\n{"key":\n{"key":',
    b'{"key":"a"}\n{"wrong":"schema"}',
])
def test_jsonl_appender_rejects_corrupt_resume_without_changing_file(tmp_path, contents):
    path = tmp_path / "progress.jsonl"
    path.write_bytes(contents)
    with pytest.raises(ValueError, match="Invalid progress row"):
        JsonlAppender(path, resume=True)
    assert path.read_bytes() == contents


def test_jsonl_appender_does_not_finish_unserializable_row(tmp_path):
    with JsonlAppender(tmp_path / "progress.jsonl", resume=True) as output:
        with pytest.raises(TypeError):
            output.append({"key": "a", "value": object()})
        assert not output.finished_keys
        assert output.append({"key": "a", "value": "ok"})


@pytest.mark.parametrize("tail", [b'{"key":', b'{"key":"snow-\xe2\x98', b'garbage'])
def test_jsonl_appender_recovers_only_incomplete_tail(tmp_path, caplog, tail):
    path = tmp_path / "progress.jsonl"
    prefix = b'{"key":"a","value":1}\n'
    path.write_bytes(prefix + tail)
    with JsonlAppender(path, resume=True) as output:
        assert output.finished_keys == {"a"}
        assert path.read_bytes() == prefix
        assert output.append({"key": "b", "value": 2})
    assert [json.loads(line) for line in path.read_bytes().splitlines()] == [
        {"key": "a", "value": 1}, {"key": "b", "value": 2},
    ]
    assert f"truncated {len(tail)} incomplete trailing bytes" in caplog.text
    assert f"{len(prefix) + len(tail)} -> {len(prefix)} bytes" in caplog.text
    assert str(path) in caplog.text


def test_jsonl_appender_recovers_partial_first_row(tmp_path, caplog):
    path = tmp_path / "progress.jsonl"
    path.write_bytes(b'{"key":')
    with JsonlAppender(path, resume=True) as output:
        assert not output.finished_keys
        assert output.append({"key": "a"})
    assert [json.loads(line) for line in path.read_text().splitlines()] == [{"key": "a"}]
    assert "7 -> 0 bytes" in caplog.text


def test_jsonl_writer_is_invisible_until_all_rows_finish(tmp_path):
    path = tmp_path / "items.jsonl"

    def rows():
        assert not path.exists()
        yield {"key": "a"}
        assert not path.exists()
        yield {"key": "b"}

    create_jsonl(path, rows())
    assert [json.loads(line) for line in path.read_text().splitlines()] == [{"key": "a"}, {"key": "b"}]
    assert list(tmp_path.iterdir()) == [path]


def test_jsonl_interruption_leaves_no_partial_final_output(tmp_path):
    path = tmp_path / "items.jsonl"

    def interrupted_rows():
        yield {"key": "a"}
        raise KeyboardInterrupt("interrupted final output")

    with pytest.raises(KeyboardInterrupt, match="interrupted final output"):
        create_jsonl(path, interrupted_rows())
    assert not path.exists()
    assert list(tmp_path.iterdir()) == []
    create_jsonl(path, [{"key": "a"}, {"key": "b"}])
    assert len(path.read_text().splitlines()) == 2


@pytest.mark.parametrize("writer,value", [
    (create_json, {"bad": object()}), (create_jsonl, [{"key": "a"}, {"bad": object()}]),
])
def test_failed_serialization_leaves_no_final_output_or_temporary_file(tmp_path, writer, value):
    path = tmp_path / "output.json"
    with pytest.raises(TypeError):
        writer(path, value)
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("writer,value", [
    (create_json, {"value": 1}), (create_jsonl, [{"value": 1}]),
])
def test_atomic_writers_sync_before_link_and_preserve_racing_writer(tmp_path, monkeypatch, writer, value):
    path = tmp_path / "output.json"
    synced = []
    real_fsync, real_link = common.os.fsync, common.os.link

    def fsync(fd):
        synced.append(fd)
        real_fsync(fd)

    def competing_link(source, destination):
        assert source.parent == path.parent
        assert synced
        assert not path.exists()
        assert json.loads(source.read_text()) == (value[0] if isinstance(value, list) else value)
        path.write_text("other writer\n")
        real_link(source, destination)

    monkeypatch.setattr(common.os, "fsync", fsync)
    monkeypatch.setattr(common.os, "link", competing_link)
    with pytest.raises(FileExistsError):
        writer(path, value)
    assert path.read_text() == "other writer\n"
    assert list(tmp_path.iterdir()) == [path]
