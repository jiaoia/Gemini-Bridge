from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TOOL = ROOT / "tools" / "summarize_trial.py"


def request(rid: str, **fields):
    value = {
        "event": "request",
        "rid": rid,
        "run_id": "run1",
        "version": "1.0.0-alpha.7",
        "model": "gemini-3.5-flash-lite",
        "outcome": "ok",
        "finish_reason": "stop",
        "started_at": "2026-12-22T18:00:00+08:00",
        "attempts": 1,
    }
    value.update(fields)
    return value


class SummarizeTrialTests(unittest.TestCase):
    def summarize(self, lines: list[str | dict], *, exclude_rids: list[str] | None = None) -> dict:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "metrics.jsonl"
            rendered = []
            for line in lines:
                rendered.append(line if isinstance(line, str) else json.dumps(line, ensure_ascii=False))
            path.write_text("\n".join(rendered) + "\n", encoding="utf-8")
            command = [sys.executable, str(TOOL), str(path), "--json"]
            if exclude_rids is not None:
                exclusions = Path(tmp) / "exclude-rids.json"
                exclusions.write_text(json.dumps(exclude_rids), encoding="utf-8")
                command.extend(["--exclude-rids", str(exclusions)])
            completed = subprocess.run(
                command,
                cwd=ROOT,
                text=True,
                capture_output=True,
                timeout=30,
            )
            self.assertEqual(completed.returncode, 0, completed.stderr)
            return json.loads(completed.stdout)

    def test_corrected_alpha5_file_is_32_23_9_with_unknown_time(self):
        completed = subprocess.run(
            [
                sys.executable,
                str(TOOL),
                str(ROOT / "docs" / "alpha5-trial-metrics-postrestart.jsonl"),
                "--json",
            ],
            cwd=ROOT,
            text=True,
            capture_output=True,
            timeout=30,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)
        summary = json.loads(completed.stdout)
        self.assertEqual(summary["totals"]["requests"], 32)
        self.assertEqual(summary["totals"]["categories"]["normal_stop"], 23)
        self.assertEqual(summary["totals"]["categories"]["post_content_stream_503"], 9)
        self.assertEqual(summary["totals"]["category_sum"], 32)
        group = summary["groups"][0]
        self.assertEqual((group["version"], group["period"], group["date"]), ("unknown", "unknown", "unknown"))
        self.assertEqual(summary["invalid_or_missing_time_records"], 32)
        self.assertEqual(summary["historical_503_without_error_origin_total"], 9)
        self.assertEqual(summary["attempts"]["unique_attempt_records"], 32)
        self.assertEqual(summary["attempts"]["declared_attempts_by_requests"], 32)
        share = group["post_content_stream_503_share"]
        self.assertEqual((share["numerator"], share["denominator"]), (9, 32))
        self.assertEqual(share["percent"], 28.13)

    def test_shanghai_periods_cross_midnight_and_unknown(self):
        lines = [
            request("a", started_at="2026-12-22T02:59:00+08:00"),
            request("b", started_at="2026-12-22T03:00:00+08:00"),
            request("c", started_at="2026-12-22T16:59:00+08:00"),
            request("d", started_at="2026-12-22T17:00:00+08:00"),
            request("e", started_at="2026-12-23T01:00:00+08:00"),
            request("f", started_at="2026-12-23T02:59:00+08:00"),
            request("g", started_at="2026-12-22T09:00:00+00:00"),
            request("h", started_at=None),
        ]
        del lines[-1]["started_at"]
        summary = self.summarize(lines)
        groups = {(group["period"], group["date"]): group["requests"] for group in summary["groups"]}
        self.assertEqual(groups[("high", "2026-12-21")], 1)
        self.assertEqual(groups[("low", "2026-12-22")], 2)
        self.assertEqual(groups[("high", "2026-12-22")], 4)
        self.assertEqual(groups[("unknown", "unknown")], 1)
        self.assertEqual(summary["totals"]["requests"], 8)

    def test_classifications_and_historical_503_evidence(self):
        lines = [
            request("normal"),
            request("length", finish_reason="length"),
            request("filter", finish_reason="content_filter"),
            request("other", finish_reason="other"),
            request(
                "direct",
                outcome="error",
                finish_reason=None,
                error_code="upstream_503",
                upstream_http_status=503,
                committed=False,
                error_origin="http",
                chars=0,
            ),
            request(
                "pre",
                outcome="error",
                finish_reason=None,
                error_code="upstream_503",
                upstream_http_status=200,
                committed=False,
                error_origin="sse",
                sse_error_code=503,
                chars=0,
            ),
            request(
                "post",
                outcome="error",
                finish_reason=None,
                error_code="upstream_503",
                upstream_http_status=200,
                committed=True,
                error_origin="sse",
                sse_error_code=503,
                chars=5,
            ),
            request(
                "legacy-post",
                outcome="error",
                finish_reason=None,
                error_code="upstream_503",
                upstream_http_status=200,
                committed=True,
                chars=5,
            ),
            request("timeout", outcome="error", finish_reason=None, error_code="header_timeout"),
            request("eof", outcome="error", finish_reason=None, error_code="upstream_eof"),
            request("cancel", outcome="cancelled", finish_reason=None, error_code="cancelled", cancel_source="client_disconnect"),
            request("other-error", outcome="error", finish_reason=None, error_code="invalid_json"),
        ]
        summary = self.summarize(lines)
        categories = summary["totals"]["categories"]
        self.assertEqual(categories["normal_stop"], 1)
        self.assertEqual(categories["length"], 1)
        self.assertEqual(categories["filter_finish"], 1)
        self.assertEqual(categories["other_finish"], 1)
        self.assertEqual(categories["direct_http_503"], 1)
        self.assertEqual(categories["pre_content_stream_503"], 1)
        self.assertEqual(categories["post_content_stream_503"], 2)
        self.assertEqual(categories["local_timeout"], 1)
        self.assertEqual(categories["eof"], 1)
        self.assertEqual(categories["cancel"], 1)
        self.assertEqual(categories["other_error"], 1)
        self.assertEqual(summary["total_lines"], len(lines))
        self.assertEqual(summary["totals"]["requests"], len(lines))
        self.assertEqual(summary["totals"]["category_sum"], len(lines))
        self.assertEqual(summary["historical_503_without_error_origin_total"], 1)

    def test_duplicates_conflicts_bad_lines_and_attempt_separate(self):
        base = request("dup")
        lines = [
            base,
            base,
            request("conflict", outcome="ok"),
            request("conflict", outcome="error", error_code="upstream_eof"),
            {"event": "request", "outcome": "ok"},
            "{bad json",
            {"event": "attempt", "rid": "dup", "run_id": "run1", "attempt": 1, "outcome": "ok"},
            {"event": "attempt", "rid": "dup", "run_id": "run1", "attempt": 1, "outcome": "ok"},
            {"event": "attempt", "rid": "orphan", "run_id": "run1", "attempt": 1, "outcome": "ok"},
            {"event": "request_shape", "error_code": "synthetic"},
        ]
        summary = self.summarize(lines)
        self.assertEqual(summary["request_duplicates"], 1)
        self.assertEqual(summary["request_conflicts"], 1)
        self.assertEqual(summary["request_missing_fields"], 1)
        self.assertEqual(summary["bad_lines"], 1)
        self.assertEqual(summary["ignored_events"], {"request_shape": 1})
        self.assertEqual(summary["totals"]["requests"], 1)
        self.assertEqual(summary["totals"]["category_sum"], 1)
        self.assertEqual(summary["attempts"]["unique_attempt_records"], 2)
        self.assertEqual(summary["attempts"]["duplicates"], 1)
        self.assertEqual(summary["attempts"]["without_request_summary"], 1)
        self.assertEqual(summary["attempts"]["declared_attempts_by_requests"], 1)

    def test_alpha8_config_group_body_target_and_connection_reuse(self):
        common = {
            "version": "1.0.0-alpha.8",
            "model": "gemini-3.5-flash-lite",
            "keepalive_seconds": 120,
            "immersive": True,
            "started_at": "2026-12-22T20:30:00+08:00",
        }
        lines = [
            request("a", body_chars=1000, body_count_quality="exact", connection_mode="reused", **common),
            request("b", body_chars=1500, body_count_quality="exact", connection_mode="reused", **common),
            request("c", body_chars=999, body_count_quality="exact", connection_mode="new", **common),
            request("d", body_chars=1501, body_count_quality="estimated", connection_mode="new", **common),
            request("e", body_chars=1000, body_count_quality="unknown", connection_mode="unknown", **common),
        ]
        summary = self.summarize(lines)
        group = summary["groups"][0]
        self.assertEqual(group["keepalive_seconds"], "120s")
        self.assertEqual(group["immersive"], "on")
        self.assertEqual(group["body_target"]["normal_stop_total"], 5)
        self.assertEqual(group["body_target"]["met"], 2)
        self.assertEqual(group["body_target"]["measurable"], 4)
        self.assertEqual(group["body_target"]["excluded_non_normal_stop"], 0)
        self.assertEqual(group["body_target"]["quality_counts"], {"exact": 3, "estimated": 1, "unknown": 1, "missing": 0})
        self.assertEqual(group["connection"]["new"], 2)
        self.assertEqual(group["connection"]["reused"], 2)
        self.assertEqual(group["connection"]["reuse_rate"], 50.0)

    def test_body_target_only_counts_normal_stop_replies(self):
        common = {
            "version": "1.0.0-alpha.8",
            "model": "gemini-3.5-flash-lite",
            "keepalive_seconds": 120,
            "immersive": False,
            "started_at": "2026-12-22T20:30:00+08:00",
        }
        lines = [
            request("ok", body_chars=1000, body_count_quality="exact", **common),
            request("ok2", body_chars=1499, body_count_quality="estimated", **common),
            request("long", finish_reason="length", body_chars=1200, body_count_quality="exact", **common),
            request("filter", finish_reason="content_filter", body_chars=1200, body_count_quality="exact", **common),
            request("error", outcome="error", finish_reason=None, error_code="upstream_503", body_chars=1200, body_count_quality="exact", **common),
            request("small", body_chars=999, body_count_quality="exact", **common),
            request("unknown", body_chars=1200, body_count_quality="unknown", **common),
        ]
        summary = self.summarize(lines)
        target = summary["groups"][0]["body_target"]
        self.assertEqual(target["normal_stop_total"], 4)
        self.assertEqual(target["met"], 2)
        self.assertEqual(target["measurable"], 3)
        self.assertEqual(target["excluded_non_normal_stop"], 3)
        self.assertEqual(target["failed_non_normal_stop"], 3)
        self.assertEqual(target["unmeasurable_normal_stop"], 1)
        self.assertEqual(target["quality_counts"]["unknown"], 1)

    def test_alpha9_body_target_details_and_three_rates(self):
        common = {
            "version": "1.0.0-alpha.9",
            "model": "gemini-3.5-flash-lite",
            "keepalive_seconds": None,
            "immersive": True,
            "length_mode": "beats_v1",
            "header_limit_s": 20,
            "started_at": "2026-12-22T19:30:00+08:00",
        }
        lines = [
            request("ok1000", body_chars=1000, body_count_quality="exact", **common),
            request("ok1100", body_chars=1100, body_count_quality="estimated", **common),
            request("query", body_chars=500, body_count_quality="exact", **common),
            request("failed", outcome="error", finish_reason=None, error_code="upstream_503",
                    body_chars=1200, body_count_quality="exact", **common),
            request("length", finish_reason="length", body_chars=1200, body_count_quality="exact", **common),
        ]
        summary = self.summarize(lines)
        group = summary["groups"][0]
        target = group["body_target"]
        self.assertEqual((target["under_1000"], target["met_1000_1500"], target["over_1500"]), (1, 2, 0))
        self.assertEqual((target["unmeasurable_normal_stop"], target["failed_non_normal_stop"]), (0, 2))
        rates = group["rates"]["all_requests"]
        self.assertEqual((rates["normal_completion_rate"]["numerator"], rates["normal_completion_rate"]["denominator"], rates["normal_completion_rate"]["percent"]), (3, 5, 60.0))
        self.assertEqual((rates["normal_reply_target_rate"]["numerator"], rates["normal_reply_target_rate"]["denominator"], rates["normal_reply_target_rate"]["percent"]), (2, 3, 66.67))
        self.assertEqual((rates["effective_long_reply_ratio"]["numerator"], rates["effective_long_reply_ratio"]["denominator"], rates["effective_long_reply_ratio"]["percent"]), (2, 5, 40.0))
        self.assertIsNone(group["rates"]["annotated_regular"])
        self.assertIsNone(group["body_target_annotated_regular"])

        annotated = self.summarize(lines, exclude_rids=["query"])
        group2 = annotated["groups"][0]
        regular = group2["rates"]["annotated_regular"]
        self.assertEqual((regular["normal_completion_rate"]["numerator"], regular["normal_completion_rate"]["denominator"]), (2, 4))
        self.assertEqual((regular["normal_reply_target_rate"]["numerator"], regular["normal_reply_target_rate"]["denominator"], regular["normal_reply_target_rate"]["percent"]), (2, 2, 100.0))
        self.assertEqual((regular["effective_long_reply_ratio"]["numerator"], regular["effective_long_reply_ratio"]["denominator"], regular["effective_long_reply_ratio"]["percent"]), (2, 4, 50.0))
        self.assertEqual(group2["annotation_excluded_requests"], 1)
        self.assertEqual(annotated["rid_exclusions"], {"count": 1, "request_matches": 1, "note": annotated["rid_exclusions"]["note"]})
        self.assertEqual(group2["body_target_annotated_regular"]["normal_stop_total"], 2)

    def test_alpha9_target_boundaries_and_failed_1200(self):
        common = {
            "version": "1.0.0-alpha.9",
            "model": "gemini-3.5-flash-lite",
            "keepalive_seconds": None,
            "immersive": True,
            "length_mode": "beats_v1",
            "header_limit_s": 20,
            "started_at": "2026-12-22T19:40:00+08:00",
        }
        lines = [
            request("b999", body_chars=999, body_count_quality="exact", **common),
            request("b1000", body_chars=1000, body_count_quality="exact", **common),
            request("b1500", body_chars=1500, body_count_quality="exact", **common),
            request("b1501", body_chars=1501, body_count_quality="exact", **common),
            request("sse503_after_1200", outcome="error", finish_reason=None, error_code="upstream_503",
                    committed=True, body_chars=1200, body_count_quality="exact", **common),
        ]
        summary = self.summarize(lines)
        target = summary["groups"][0]["body_target"]
        self.assertEqual(target["normal_stop_total"], 4)
        self.assertEqual(target["measurable"], 4)
        self.assertEqual(target["met"], 2)
        self.assertEqual(target["under_1000"], 1)
        self.assertEqual(target["over_1500"], 1)
        self.assertEqual(target["unmeasurable_normal_stop"], 0)
        self.assertEqual(target["failed_non_normal_stop"], 1)
        rates = summary["groups"][0]["rates"]["all_requests"]
        self.assertEqual(rates["normal_completion_rate"]["numerator"], 4)
        self.assertEqual(rates["effective_long_reply_ratio"]["numerator"], 2)
        self.assertEqual(rates["effective_long_reply_ratio"]["denominator"], 5)

    def test_alpha9_derived_times_late_header_and_context(self):
        common = {
            "version": "1.0.0-alpha.9",
            "model": "gemini-3.5-flash-lite",
            "keepalive_seconds": None,
            "immersive": True,
            "length_mode": "legacy",
            "header_limit_s": 20,
            "started_at": "2026-12-22T18:30:00+08:00",
        }
        lines = [
            request("a", header_ms=13000, headers_sent_ms=700, first_body_ms=1000, first_write_ms=1500,
                    cold_start=True, input_chars=123, message_count=2, max_output_tokens=4000, **common),
            request("b", header_ms=11000, headers_sent_ms=500, first_body_ms=2000, first_write_ms=1800,
                    cold_start=False, input_chars=456, message_count=3, max_output_tokens=None, **common),
            request("c", header_ms=19000, headers_sent_ms=600, first_body_ms=3000, first_write_ms=3500,
                    finish_reason="length", cold_start=False, input_chars=789, message_count=4, **common),
            request("d", header_ms=20000, headers_sent_ms=800, first_body_ms=4000, first_write_ms=4500,
                    cold_start=False, input_chars=0, message_count=1, max_output_tokens=1000, **common),
            request("e", header_ms=21000, headers_sent_ms=900, first_body_ms=5000, first_write_ms=5500,
                    cold_start=False, **common),
        ]
        summary = self.summarize(lines)
        group = summary["groups"][0]
        self.assertEqual(group["length_mode"], "legacy")
        self.assertEqual(group["header_limit_s"], "20s")
        derived = group["derived"]
        self.assertEqual(derived["first_write_minus_first_body_ms"]["n"], 4)
        self.assertEqual(derived["first_write_minus_first_body_ms"]["unknown"], 1)
        self.assertEqual(derived["first_write_minus_first_body_ms"]["median"], 500.0)
        self.assertEqual(derived["header_minus_headers_sent_ms"]["n"], 5)
        self.assertEqual(derived["header_minus_headers_sent_ms"]["unknown"], 0)
        self.assertEqual(derived["header_minus_headers_sent_ms"]["median"], 18400.0)
        late = group["late_header_stop_12_20s"]
        self.assertEqual(late["header_stop_count"], 2)
        self.assertEqual(late["rids"], ["a", "d"])
        context = group["context"]
        self.assertEqual(context["cold_start_true"], 1)
        self.assertEqual(context["cold_start_false"], 4)
        self.assertEqual(context["max_output_tokens"]["4000"], 1)
        self.assertEqual(context["max_output_tokens"]["1000"], 1)

    def test_alpha9_retry_chain_confirmed_candidate_and_windows(self):
        common = {
            "version": "1.0.0-alpha.9",
            "model": "gemini-3.5-flash-lite",
            "keepalive_seconds": None,
            "immersive": False,
            "length_mode": "off",
            "header_limit_s": 12,
        }
        lines = [
            request("c1", run_id="confirmed", started_at="2026-12-22T18:00:00.000+08:00",
                    total_ms=1000, outcome="error", finish_reason=None, error_code="header_timeout",
                    committed=False, downstream_http_status=504, chars=0, **common),
            request("c2", run_id="confirmed", started_at="2026-12-22T18:00:01.250+08:00",
                    total_ms=2000, outcome="error", finish_reason=None, error_code="upstream_503",
                    committed=False, downstream_http_status=503, chars=0, **common),
            request("c3", run_id="confirmed", started_at="2026-12-22T18:00:03.750+08:00",
                    total_ms=1000, committed=True, downstream_http_status=200, **common),
            request("u1", run_id="candidate", started_at="2026-12-22T18:10:00.000+08:00",
                    total_ms=1000, outcome="error", finish_reason=None, error_code="header_timeout",
                    committed=False, chars=0, **common),
            request("u2", run_id="candidate", started_at="2026-12-22T18:10:01.250+08:00",
                    total_ms=2000, outcome="error", finish_reason=None, error_code="upstream_503",
                    committed=False, chars=0, **common),
            request("u3", run_id="candidate", started_at="2026-12-22T18:10:03.750+08:00",
                    total_ms=1000, committed=True, downstream_http_status=200, **common),
            request("x1", run_id="outside", started_at="2026-12-22T18:20:00.000+08:00",
                    total_ms=1000, outcome="error", finish_reason=None, error_code="header_timeout",
                    committed=False, downstream_http_status=504, chars=0, **common),
            request("x2", run_id="outside", started_at="2026-12-22T18:20:01.500+08:00",
                    total_ms=1000, committed=True, downstream_http_status=200, **common),
            request("y1", run_id="committed", started_at="2026-12-22T18:30:00.000+08:00",
                    total_ms=1000, outcome="error", finish_reason=None, error_code="upstream_503",
                    committed=True, downstream_http_status=200, chars=10, **common),
            request("y2", run_id="committed", started_at="2026-12-22T18:30:01.250+08:00",
                    total_ms=1000, committed=True, downstream_http_status=200, **common),
        ]
        summary = self.summarize(lines)
        analysis = summary["retry_chain_analysis"]
        self.assertEqual(len(analysis["chains"]), 2)
        chain = next(c for c in analysis["chains"] if c["run_id"] == "confirmed")
        self.assertEqual([r["rid"] for r in chain["requests"]], ["c1", "c2", "c3"])
        self.assertEqual([r["gap_from_previous_end_ms"] for r in chain["requests"][1:]], [250.0, 500.0])
        self.assertEqual(chain["total_span_ms"], 4750.0)
        self.assertEqual(chain["evidence"], "confirmed")
        self.assertNotIn("outside", [pair["run_id"] for pair in analysis["pairs"]])
        candidate = [
            item for item in analysis["chains"] if item["run_id"] == "candidate"
        ]
        self.assertEqual(candidate[0]["evidence"], "time_candidate_unknown_downstream")

    def test_alpha9_old_three_request_chain_is_time_candidate_only(self):
        completed = subprocess.run(
            [sys.executable, str(TOOL), str(ROOT / "docs" / "alpha8-natural-trial-metrics.jsonl"), "--json"],
            cwd=ROOT, text=True, capture_output=True, timeout=30,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)
        summary = json.loads(completed.stdout)
        chains = summary["retry_chain_analysis"]["chains"]
        target = [c for c in chains if [r["rid"] for r in c["requests"]] == [
            "2876dd50e3a46e0a", "449f440fb743373b", "80583a478657f5f2"
        ]]
        self.assertEqual(len(target), 1)
        chain = target[0]
        self.assertEqual(chain["evidence"], "time_candidate_unknown_downstream")
        self.assertAlmostEqual(chain["total_span_ms"], 27756.31, places=2)
        gaps = [r["gap_from_previous_end_ms"] for r in chain["requests"][1:]]
        self.assertAlmostEqual(gaps[0], 288.73, places=2)
        self.assertAlmostEqual(gaps[1], 519.96, places=2)

    def test_alpha10_groups_keep_budget_and_cleanup_apart(self):
        common = {
            "version": "1.0.0-alpha.10",
            "model": "gemini-3.5-flash-lite",
            "keepalive_seconds": None,
            "immersive": True,
            "length_mode": "user_tail_v1",
            "header_limit_s": 20,
            "started_at": "2026-12-23T04:00:00+08:00",
            "input_chars": 10000,
        }
        lines = [
            request(
                "t1", output_budget_enabled=False, history_cleanup="off",
                body_chars=1450, body_count_quality="exact",
                cleanup_removed_blocks=0, cleanup_saved_chars=0,
                cleanup_result="off", **common,
            ),
            request(
                "t2", output_budget_enabled=True, history_cleanup="off",
                body_chars=1200, body_count_quality="exact",
                cleanup_removed_blocks=0, cleanup_saved_chars=0,
                cleanup_result="off", **common,
            ),
            request(
                "t3", output_budget_enabled=True, history_cleanup="dedupe_v1",
                body_chars=1200, body_count_quality="exact",
                cleanup_removed_blocks=2, cleanup_saved_chars=136,
                cleanup_result="cleaned", **common,
            ),
        ]
        summary = self.summarize(lines)
        self.assertEqual(len(summary["groups"]), 3)
        by_key = {
            (group["output_budget"], group["history_cleanup"]): group
            for group in summary["groups"]
        }
        self.assertIn(("off", "off"), by_key)
        self.assertIn(("on", "off"), by_key)
        self.assertIn(("on", "dedupe_v1"), by_key)
        t1 = by_key[("off", "off")]
        self.assertEqual(t1["body_target"]["met"], 1)
        self.assertEqual(t1["body_target_1000_1400"]["met"], 0)
        t3 = by_key[("on", "dedupe_v1")]
        self.assertEqual(t3["cleanup"]["hit_requests"], 1)
        self.assertEqual(t3["cleanup"]["removed_blocks"], 2)
        self.assertEqual(t3["cleanup"]["saved_chars"], 136)
        self.assertEqual(t3["cleanup"]["saved_percent_of_enabled_input"], 1.36)
        rates = t1["rates"]["all_requests"]
        self.assertEqual(rates["normal_reply_target_rate"]["numerator"], 1)
        self.assertEqual(rates["normal_reply_target_1000_1400_rate"]["numerator"], 0)

    def test_text_output_has_no_data_for_missing_stats(self):
        summary = self.summarize([{"event": "request", "rid": "x", "outcome": "cancelled", "version": "v", "model": "m"}])
        stats = summary["groups"][0]["stats"]["success"]
        self.assertEqual(stats["first_body_ms"]["display"], "无数据")
        self.assertEqual(summary["groups"][0]["stages"]["reached_npc"], None)


if __name__ == "__main__":
    unittest.main()
