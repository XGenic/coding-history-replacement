import base64
from dataclasses import FrozenInstanceError
import json
import pickle
from types import SimpleNamespace
import zlib

import pytest

from exp02.common import data_dir, hashed_seed
from exp02.problems import (
    build_problem_files,
    decode_private_tests,
    dedupe_hidden_tests,
    load_problems,
    parameter_names,
    prepare_problem,
    public_view,
    PROBLEM_DIRECTORY,
    split_problems,
)
from exp02.prompts import PROMPT_VERSION, build_prompt, feedback_prompt, no_code_prompt


def encoded(tests):
    return base64.b64encode(zlib.compress(pickle.dumps(json.dumps(tests)))).decode("ascii")


def case(input="[1, 2]", output="3", testtype="functional"):
    return {"input": input, "output": output, "testtype": testtype}


def raw_row(**changes):
    row = {
        "question_id": "1234",
        "question_title": "Sum the values",
        "question_content": "Given nums, sum its values. Example: nums = [1, 2], answer = 3.",
        "contest_date": "2025-01-18T19:30:00",
        "platform": "leetcode",
        "difficulty": "medium",
        "starter_code": "class Solution:\n    def solve(self, nums: List[int]) -> int:\n        ",
        "metadata": json.dumps({"func_name": "solve"}),
        "public_test_cases": json.dumps([case()]),
        "private_test_cases": encoded([case("[1,2]", "3"), case("[739981,834711]", "1574692")]),
    }
    row.update(changes)
    return row


def test_private_decode_follows_lcb_encoding():
    tests = [case(), case("[4,5]", "9")]
    assert decode_private_tests(encoded(tests)) == tests
    with pytest.raises(ValueError):
        decode_private_tests("not base64!")
    wrong = base64.b64encode(zlib.compress(pickle.dumps(tests))).decode("ascii")
    with pytest.raises(ValueError, match="JSON string"):
        decode_private_tests(wrong)


def test_dedupe_uses_pair_and_ignores_json_whitespace():
    visible = [case("[1, 2]\n{\"a\": 1, \"b\": 2}", "[3, 4]")]
    duplicate = case('[1,2]\n{"b":2,"a":1}', "[3,4]")
    changed_output = case(duplicate["input"], "[3,5]")
    hidden = dedupe_hidden_tests(visible, [duplicate, changed_output, changed_output])
    assert hidden == [{"input": changed_output["input"], "output": changed_output["output"]}]


def test_private_duplicates_keep_first_representation_and_log_source_indices():
    row = raw_row(private_test_cases=encoded([
        case("[1,2]", "3"), case("[4, 5]", "9"), case("[4,5]", "9"),
        case("[6,7]", "13"), case("[4, 5]", "9"),
    ]))
    problem, failures = prepare_problem(row, "fixture")
    assert not failures
    assert problem["hidden_tests"] == [
        {"input": "[4, 5]", "output": "9"}, {"input": "[6,7]", "output": "13"},
    ]
    assert problem["test_deduplication"] == [
        {"private_index": 0, "reason": "public_overlap"},
        {"private_index": 2, "reason": "duplicate_hidden_pair", "first_private_index": 1},
        {"private_index": 4, "reason": "duplicate_hidden_pair", "first_private_index": 1},
    ]


@pytest.mark.parametrize("annotation", ["ListNode", "Optional[ListNode]", "List[TreeNode]", '"Optional[Node]"', "TreeNode | None"])
def test_rejects_non_json_signature(annotation):
    row = raw_row(starter_code=f"class Solution:\n    def solve(self, nums: {annotation}) -> int:\n        ")
    problem, exclusions = prepare_problem(row, "test6.jsonl")
    assert problem is None
    reason = next(item for item in exclusions if item["reason"] == "non_json_signature")
    assert any(name in reason["unsupported_types"] for name in ("ListNode", "TreeNode", "Node"))


def test_rejects_non_json_return_annotation():
    problem, exclusions = prepare_problem(raw_row(starter_code="class Solution:\n    def solve(self, nums: List[int]) -> Optional[TreeNode]:\n        "), "fixture")
    assert problem is None
    assert "non_json_signature" in {item["reason"] for item in exclusions}


@pytest.mark.parametrize("kind,input,output", [
    ("public", "[1]\nnot-json", "1"),
    ("private", "[1]", "NaN"),
    ("private", "[1]", "(1, 2)"),
    ("public", "Infinity", "1"),
])
def test_rejects_non_json_test_values(kind, input, output):
    tests = [case(input, output)]
    field = "public_test_cases" if kind == "public" else "private_test_cases"
    value = json.dumps(tests) if kind == "public" else encoded(tests)
    problem, exclusions = prepare_problem(raw_row(**{field: value}), "fixture")
    assert problem is None
    assert "non_json_tests" in {item["reason"] for item in exclusions}


def test_logs_all_applicable_eligibility_failures():
    row = raw_row(difficulty="easy", starter_code="class Solution:\n    def solve(self, nums: ListNode) -> int:\n        ", public_test_cases=json.dumps([case(testtype="stdin")]))
    problem, exclusions = prepare_problem(row, "fixture")
    assert problem is None
    assert {item["reason"] for item in exclusions} == {"difficulty_not_medium_or_hard", "non_json_signature", "non_functional_tests"}
    assert all(item["problem_id"] == "1234" and item["stage"] == "m1_eligibility" for item in exclusions)


@pytest.mark.parametrize("changes,reason", [
    ({"metadata": "{}"}, "missing_func_name"),
    ({"private_test_cases": encoded([case("[1,2]", "3")])}, "no_hidden_tests_after_dedupe"),
    ({"platform": "atcoder"}, "platform_not_leetcode"),
])
def test_remaining_eligibility_rules(changes, reason):
    problem, exclusions = prepare_problem(raw_row(**changes), "fixture")
    assert problem is None
    assert reason in {item["reason"] for item in exclusions}


def test_deterministic_split_matches_lowest_hashed_seeds():
    problems = [{"id": str(index)} for index in range(160)]
    expected = set(sorted((p["id"] for p in problems), key=lambda id: (hashed_seed("split", id), id))[:10])
    first = split_problems(problems)
    reversed_split = split_problems(list(reversed(problems)))
    assert {p["id"] for p in first if p["split"] == "dev"} == expected
    assert {p["id"] for p in reversed_split if p["split"] == "dev"} == expected
    assert sum(p["split"] == "pilot_pool" for p in first) == 150


def test_public_view_and_prompt_text():
    problem, exclusions = prepare_problem(raw_row(), "fixture")
    assert not exclusions
    public = public_view(problem)
    assert not hasattr(public, "hidden_tests")
    with pytest.raises(FrozenInstanceError):
        public.id = "new"
    public.visible_tests[0]["input"] = "[1,2]"
    assert problem["visible_tests"][0]["input"] == "[1, 2]"
    assert parameter_names(public.starter_code, public.func_name) == ("nums",)
    assert PROMPT_VERSION == "build-v1"
    assert build_prompt(public) == (
        "Solve the following programming problem in Python 3.\n\n"
        + public.statement + "\n\nComplete this starter code:\n```python\n"
        + public.starter_code + "\n```\n\nUse only the Python standard library. Briefly explain your approach, then give the complete `class Solution` in a single ```python code block."
    )
    assert no_code_prompt() == "I couldn't find a Python code block in your reply. Give the complete `class Solution` in a single ```python code block."


@pytest.mark.parametrize("status,label,detail_label", [("pass", "passed", "Got"), ("fail", "failed", "Got"), ("timeout", "timed out", "Error"), ("error", "raised an error", "Error")])
def test_feedback_formats_visible_examples(status, label, detail_label):
    problem, _ = prepare_problem(raw_row(), "fixture")
    text = feedback_prompt(public_view(problem), [SimpleNamespace(status=status, detail="9" if status == "fail" else "x" * 400)])
    assert f"Example 1: {label}\n  Input: nums = [1,2]\n  Expected: 3\n  {detail_label}: " in text
    assert "x" * 301 not in text
    assert text.endswith("Fix the solution. Briefly explain what you changed, then give the complete `class Solution` in a single ```python code block.")


def test_feedback_requires_visible_result_count():
    problem, _ = prepare_problem(raw_row(), "fixture")
    with pytest.raises(ValueError, match="one result"):
        feedback_prompt(public_view(problem), [])


def test_streamed_pipeline_selects_recent_and_refuses_overwrite(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    rows = [
        raw_row(question_id="old", contest_date="2024-01-01T00:00:00"),
        raw_row(question_id="b", contest_date="2025-01-01T00:00:00", difficulty="hard"),
        raw_row(question_id="a", contest_date="2025-01-01T00:00:00"),
        raw_row(question_id="new", contest_date="2025-02-01T00:00:00"),
        raw_row(question_id="easy", difficulty="easy"),
    ]
    (raw / "test.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    out = tmp_path / "problems"
    summary = build_problem_files(raw, out, pool_size=3, dev_size=1)
    problems = [json.loads(line) for line in (out / "problems.jsonl").read_text().splitlines()]
    assert [p["id"] for p in problems] == ["new", "a", "b"]
    assert sum(p["split"] == "dev" for p in problems) == 1
    assert summary["counts_by_reason"] == {"difficulty_not_medium_or_hard": 1, "outside_recent_pool": 1}
    assert summary["hidden_test_counts"]["histogram"] == {"1": 3}
    original = {path.name: path.read_bytes() for path in out.iterdir()}
    with pytest.raises(FileExistsError):
        build_problem_files(raw, out, pool_size=3, dev_size=1)
    assert original == {path.name: path.read_bytes() for path in out.iterdir()}


def _assert_no_hidden_leaks(problem):
    public = public_view(problem)
    prompts = [build_prompt(public), no_code_prompt()]
    for status in ("pass", "fail", "timeout", "error"):
        results = [SimpleNamespace(status=status, detail="synthetic visible result") for _ in public.visible_tests]
        prompts.append(feedback_prompt(public, results))
    for test in problem["hidden_tests"]:
        hidden_input = test["input"]
        if hidden_input not in problem["statement"]:
            for prompt in prompts:
                assert hidden_input not in prompt, f"Hidden input leaked for {problem['id']}: {hidden_input[:100]!r}"


def test_fixture_hidden_inputs_never_appear_in_prompts():
    problem, _ = prepare_problem(raw_row(), "fixture")
    _assert_no_hidden_leaks(problem)


@pytest.mark.skipif(not data_dir(PROBLEM_DIRECTORY, "problems.jsonl").exists(), reason="Derived LCB pool has not been built")
def test_all_derived_problems_keep_hidden_inputs_out_of_all_build_prompts():
    problems = load_problems(None)
    assert len(problems) == 160
    assert len(load_problems("dev")) == 10
    assert len(load_problems("pilot_pool")) == 150
    for problem in problems:
        hidden = problem["hidden_tests"]
        assert dedupe_hidden_tests(problem["visible_tests"], hidden) == hidden
        _assert_no_hidden_leaks(problem)


def test_run_dataset_identity_rejects_legacy_and_changed_splits(tmp_path, monkeypatch):
    from exp02 import common, problems

    monkeypatch.setattr(common, "EXP_DIR", tmp_path)
    directory = common.data_dir(PROBLEM_DIRECTORY)
    common.create_jsonl(directory / "problems.jsonl", [{"id": "fixture"}])
    summary = {"dataset_version": problems.DATASET_VERSION,
               "problems_sha256": common.sha256_file(directory / "problems.jsonl")}
    common.create_json(directory / "summary.json", summary)
    root = tmp_path / "new"
    expected = {**summary, "split": "dev"}
    assert problems.bind_run_dataset(root, "dev") == expected
    assert problems.bind_run_dataset(root) == expected
    with pytest.raises(ValueError, match="different split"):
        problems.bind_run_dataset(root, "pilot_pool")
    legacy = tmp_path / "legacy"
    common.create_jsonl(legacy / "transcripts.jsonl", [{"old": True}])
    with pytest.raises(ValueError, match="no dataset identity"):
        problems.bind_run_dataset(legacy, "dev")
    assert not (legacy / "dataset.json").exists()
    (directory / "problems.jsonl").write_text("corrupted")
    with pytest.raises(ValueError, match="dataset hash"):
        problems.bind_run_dataset(root, "dev")
