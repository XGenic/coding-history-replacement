"""Synthetic consumer-visible integrity/map/accounting regressions; no return reads."""
from __future__ import annotations

from contextlib import contextmanager
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import tarfile
import tempfile
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SPEC = importlib.util.spec_from_file_location("_synthetic_letter_return", HERE / "return_intake.py")
intake = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(intake)


def encoded(value):
    return (json.dumps(value, sort_keys=True, separators=(",", ":")) + "\n").encode()


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


@contextmanager
def archive_fixture(h, *, duplicate=False, foreign=False):
    with tempfile.TemporaryDirectory() as temporary:
        operation = Path(temporary)
        directory = operation / "export"
        (directory / "science").mkdir(parents=True)
        data = {name: b"{}\n" for name in h.EXPORT_FILES - {"export-manifest.json", "public-output.sha256"}}
        approval_digest, receipt_digest = digest(data["ops-approval.json"]), digest(data["science/receipt.json"])
        common = {"run_id": intake.STAGE, "stage_sha256": intake.STAGE_SHA256,
                  "approval_sha256": approval_digest, "boot_id": "synthetic-boot", "token": "f" * 32}
        manifest = {**common, "schema": intake.STAGE + "-public-export-v1", "completion_claim": True,
                    "missing_scientific_files": [], "files_sha256": {name: digest(raw) for name, raw in data.items()}}
        data["export-manifest.json"] = encoded(manifest)
        data["public-output.sha256"] = "".join(f"{digest(data[name])}  {name}\n" for name in sorted(data)).encode()
        for name, raw in data.items():
            (directory / name).write_bytes(raw)
        archive = operation / "public-export.tar"
        with tarfile.open(archive, "w") as bundle:
            member = tarfile.TarInfo("science")
            member.type, member.mode = tarfile.DIRTYPE, 0o755
            bundle.addfile(member)
            for name, raw in data.items():
                member = tarfile.TarInfo(name)
                member.mode, member.size = 0o644, len(raw)
                bundle.addfile(member, io.BytesIO(raw))
            if duplicate or foreign:
                member = tarfile.TarInfo("science/scores.jsonl" if duplicate else "../foreign")
                member.size = 3
                bundle.addfile(member, io.BytesIO(b"{}\n"))
        archive_digest = digest(archive.read_bytes())
        record = {**common, "archive": "public-export.tar", "size": archive.stat().st_size,
                  "sha256": archive_digest, "completion_claim": True}
        record_bytes = encoded(record)
        (operation / "archive.json").write_bytes(record_bytes)
        (operation / "approval.json").write_bytes(data["ops-approval.json"])
        with patch.multiple(intake, RETURN_SHA256=archive_digest, ARCHIVE_RECORD_SHA256=digest(record_bytes),
                            APPROVAL_SHA256=approval_digest, RECEIPT_SHA256=receipt_digest):
            yield operation


class ReturnIntegrityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Authenticated helper source only: load_inputs is deliberately not called.
        _, cls.h = intake._support(ROOT)

    def cell(self, order="cur_first"):
        letters = ({"incumbent": "B", "alternative": "A"} if order == "cur_first"
                   else {"incumbent": "A", "alternative": "B"})
        context = {"problem_id": "synthetic", "b_id": "s00", "condition": "native_full_ba",
                   "order": order, "label_layout": "BA", "letters": letters,
                   "current_letter": letters["incumbent"]}
        values = {"A": -3.0, "B": -1.0}
        score = {**context, "logprob": values, "logprob_A": values["A"], "logprob_B": values["B"],
                 "logodds_keep": values[letters["incumbent"]] - values[letters["alternative"]]}
        return score, context

    def test_physical_order_not_letter_order_determines_keep_sign(self):
        first = intake._cell(*self.cell("cur_first"), self.h)
        second = intake._cell(*self.cell("alt_first"), self.h)
        self.assertEqual(first["logodds_keep"], 2.0)
        self.assertEqual(second["logodds_keep"], -2.0)
        self.assertEqual(first["letters"]["incumbent"], "B")
        self.assertEqual(second["letters"]["incumbent"], "A")

    def test_ab_map_or_signed_only_reconstruction_is_refused(self):
        score, context = self.cell()
        for changed in ({"letters": {"incumbent": "A", "alternative": "B"}},
                        {"label_layout": "AB"}, {"logodds_keep": -2.0},
                        {"logprob_A": -2.5}, {"current_letter": "A"}):
            with self.subTest(changed=changed), self.assertRaises(ValueError):
                intake._cell({**score, **changed}, context, self.h)

    def test_nonfinite_boolean_or_overfull_raw_probabilities_are_refused(self):
        score, context = self.cell()
        for values in ({"A": True, "B": -1.0}, {"A": float("nan"), "B": -1.0},
                       {"A": float("-inf"), "B": -1.0}, {"A": 0.0, "B": 0.0},
                       {"A": .01, "B": -3.0}):
            changed = {**score, "logprob": values, "logprob_A": values["A"], "logprob_B": values["B"]}
            with self.subTest(values=values), self.assertRaises(ValueError):
                intake._cell(changed, context, self.h)

    def test_altered_extracted_scientific_bytes_are_refused(self):
        with archive_fixture(self.h) as operation:
            (operation / "export/science/scores.jsonl").write_bytes(b'{"foreign":true}\n')
            with self.assertRaises(ValueError):
                intake._archive(operation, self.h)

    def test_pinned_archive_cannot_add_duplicate_or_traversal_member(self):
        for flags in ({"duplicate": True}, {"foreign": True}):
            with self.subTest(flags=flags), archive_fixture(self.h, **flags) as operation:
                with self.assertRaises(ValueError):
                    intake._archive(operation, self.h)

    def test_allowlisted_path_cannot_be_replaced_by_symlink(self):
        with archive_fixture(self.h) as operation:
            score = operation / "export/science/scores.jsonl"
            target = operation / "same-bytes"
            target.write_bytes(score.read_bytes())
            score.unlink()
            score.symlink_to(target)
            with self.assertRaises(ValueError):
                intake._archive(operation, self.h)

    @contextmanager
    def accounting_fixture(self):
        with tempfile.TemporaryDirectory() as temporary:
            operation = Path(temporary)
            as_of = 1800000000
            timestamp = as_of + 1800
            stamp = datetime.fromtimestamp(timestamp, timezone.utc).isoformat().replace("+00:00", "Z")
            raw = f"VOLUME_UNMOUNTED\n{stamp}\n{timestamp}\n".encode()
            (operation / "unmount.log").write_bytes(raw)
            approval = {"accounting_as_of_unix": as_of, "provider_stop_by_unix": as_of + 3600,
                        "job_deadline_unix": as_of + 2400, "accrued_usd": ".25", "budget_usd": "2.50",
                        "gpu_usd_per_hour": "1.0", "volume_usd_per_hour": ".1",
                        "ip_usd_per_hour": ".01", "other_usd_per_hour": ".09"}
            ops = {"reservation": {"created_at_unix": as_of + 100},
                   "status": {"finished_at_unix": as_of + 1700, "accounting": {"basis": "synthetic"}}}
            with patch.object(intake, "UNMOUNT_SHA256", digest(raw)):
                yield operation, approval, ops

    def test_all_rate_components_accrue_without_claiming_invoice_or_shutdown(self):
        with self.accounting_fixture() as (operation, approval, ops):
            cost = intake._cost(operation, approval, ops, self.h,
                                approval["accounting_as_of_unix"] + 1750, approval["accounting_as_of_unix"] + 1760)
        self.assertEqual(float(cost["estimated_usd_through_unmount"]), .85)
        self.assertEqual(float(cost["projected_usd_through_provider_deadline"]), 1.45)
        self.assertEqual(cost["host_job_elapsed_seconds"], 1660)
        self.assertEqual(cost["host_status_elapsed_seconds"], 1600)
        self.assertFalse(cost["provider_invoice_verified"])
        self.assertFalse(cost["provider_stop_timestamp_verified"])
        self.assertIn("owner-reported", cost["provider_state"])

    def test_unmount_below_budget_does_not_hide_overbudget_stop_headroom(self):
        with self.accounting_fixture() as (operation, approval, ops):
            approval["budget_usd"] = "1.00"
            with self.assertRaises(ValueError):
                intake._cost(operation, approval, ops, self.h,
                             approval["accounting_as_of_unix"] + 1750, approval["accounting_as_of_unix"] + 1760)

    def test_nonfinite_rate_or_unmount_before_finish_is_refused(self):
        with self.accounting_fixture() as (operation, approval, ops):
            changed = {**approval, "ip_usd_per_hour": "NaN"}
            with self.assertRaises(ValueError):
                intake._cost(operation, changed, ops, self.h,
                             approval["accounting_as_of_unix"] + 1750, approval["accounting_as_of_unix"] + 1760)
            changed_ops = deepcopy(ops)
            changed_ops["status"]["finished_at_unix"] = approval["provider_stop_by_unix"]
            with self.assertRaises(ValueError):
                intake._cost(operation, approval, changed_ops, self.h,
                             approval["accounting_as_of_unix"] + 1750, approval["accounting_as_of_unix"] + 1760)


if __name__ == "__main__":
    unittest.main()
