import contextlib
import io
import json
import re
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

import decision_gate as dg

HERE = Path(__file__).resolve().parent


def noul(p, gold=None, rid="n"):
    rec = {"id": rid, "type": "noul", "noul": p}
    if gold is not None:
        rec["gold"] = gold
    return rec


def choice(conf, gold="a", pick="a"):
    return {"id": "c", "type": "choice", "choice": pick, "confidence": conf,
            "probabilities": {"a": 0.8, "b": 0.2}, "gold": gold}


def cli(*args):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = dg.main(list(args))
    return code, out.getvalue(), err.getvalue()


class Routing(unittest.TestCase):
    def names(self, records, accept=0.9, review=0.6):
        return [r["route"] for r in dg.route(records, accept, review)]

    def test_boundaries_are_inclusive(self):
        records = [choice(c) for c in (0.9, 0.899999, 0.6, 0.599999)]
        self.assertEqual(self.names(records), ["accept", "review", "review", "reject"])

    def test_noul_uses_confidence_of_the_answer_either_way(self):
        records = [noul(p) for p in (0.9, 0.1, 0.4, 0.5)]
        self.assertEqual(self.names(records), ["accept", "accept", "review", "reject"])

    def test_float_noise_does_not_flip_a_boundary(self):
        # 1 - 0.3 and 1 - 0.7 style arithmetic must land on the decimal.
        for percent in range(0, 50):
            p, limit = percent / 100, (100 - percent) / 100
            self.assertEqual(self.names([noul(p)], limit, limit), ["accept"], p)

    def test_route_keeps_input_and_adds_reason(self):
        record = choice(0.95)
        out = dg.route([record], 0.9, 0.6)[0]
        self.assertEqual(out["reason"], "confidence 0.95 >= accept 0.9")
        self.assertNotIn("route", record)

    def test_bad_thresholds(self):
        for accept, review in ((0.5, 0.6), (1.1, 0.5), (0.9, -0.1), (float("nan"), 0.5)):
            with self.assertRaises(dg.InputError):
                dg.route([noul(0.9)], accept, review)


class Math(unittest.TestCase):
    # 0.95 confidence: 1 of 2 right. 0.65 confidence: 2 of 2 right.
    known = [noul(0.95, True), noul(0.95, False), noul(0.65, True), noul(0.35, False),
             noul(0.99)]  # unlabelled, must be ignored

    def test_ece_known_case(self):
        cal = dg.calibration(self.known)
        self.assertEqual(cal["n"], 4)
        # 0.5 * |0.5 - 0.95| + 0.5 * |1.0 - 0.65| = 0.4
        self.assertAlmostEqual(cal["ece"], 0.4)
        self.assertEqual([b["n"] for b in cal["bins"]], [0] * 6 + [2, 0, 0, 2])

    def test_confidence_one_goes_in_last_bin(self):
        self.assertEqual(dg.calibration([noul(1.0, True)])["bins"][9]["n"], 1)

    def test_brier(self):
        scores = dg.brier(self.known)
        expected = (0.05**2 + 0.95**2 + 0.35**2 + 0.35**2) / 4
        self.assertAlmostEqual(scores["noul"]["score"], expected)
        self.assertIsNone(scores["choice"]["score"])
        self.assertAlmostEqual(dg.brier([choice(0.8)])["choice"]["score"], 0.08)
        # gold label missing from probabilities still counts against the model
        self.assertAlmostEqual(dg.brier([choice(0.8, gold="z")])["choice"]["score"], 1.68)

    def test_score_tolerance_boundary(self):
        rec = {"id": "s", "type": "score", "score": 0.8, "confidence": 0.7, "gold": 0.7}
        self.assertTrue(dg.is_correct(rec, 0.1))
        self.assertFalse(dg.is_correct(rec, 0.09))

    def test_sweep(self):
        rows = dg.sweep(self.known, thresholds=(0.5, 0.9, 1.0))
        self.assertEqual([r["accepted"] for r in rows], [5, 3, 0])
        self.assertEqual([r["coverage"] for r in rows], [1.0, 0.6, 0.0])
        self.assertEqual([r["errors"] for r in rows], [1, 1, 0])
        self.assertEqual([r["accuracy"] for r in rows], [0.75, 0.5, None])

    def test_no_gold(self):
        data = dg.report([noul(0.7)])
        self.assertIsNone(data["accuracy"])
        self.assertIsNone(data["calibration"]["ece"])
        self.assertIn("n/a", dg.format_report(data))


class BadInput(unittest.TestCase):
    def test_errors_name_the_line(self):
        good = json.dumps(noul(0.5))
        bad = [
            "{nope", "[1]", '{"type":"noul","noul":0.5}',
            '{"id":"x","type":"other"}', '{"id":"x","type":"noul","noul":1.2}',
            '{"id":"x","type":"noul","noul":NaN}', '{"id":"x","type":"noul","noul":true}',
            '{"id":"x","type":"noul","noul":0.5,"gold":"yes"}',
            '{"id":"x","type":"choice","choice":"a"}',
            '{"id":"x","type":"choice","choice":"a","confidence":0.5,"probabilities":{"a":0.2}}',
            '{"id":"x","type":"score","score":1e999,"confidence":0.5}',
            '{"id":"x","type":"score","score":' + "9" * 400 + ',"confidence":0.5}',
            b"\xff\xfe",
        ]
        for line in bad:
            with self.subTest(line=line[:60]):
                with self.assertRaisesRegex(dg.InputError, "^line 3: "):
                    dg.parse_lines([good, "", line])

    def test_blank_and_bom(self):
        self.assertEqual(len(dg.parse_lines(["\ufeff" + json.dumps(noul(0.5)), "  \n"])), 1)
        with self.assertRaises(dg.InputError):
            dg.parse_lines([])

    def test_cli_exits_non_zero_and_writes_nothing(self):
        with tempfile.TemporaryDirectory() as tmp:
            source, target = Path(tmp, "in.jsonl"), Path(tmp, "out.jsonl")
            source.write_text(json.dumps(noul(0.5)) + "\n{bad\n")
            code, out, err = cli("route", str(source), "-o", str(target))
            self.assertEqual((code, out), (2, ""))
            self.assertIn("line 2", err)
            self.assertFalse(target.exists())
            self.assertEqual(cli("report", str(Path(tmp, "missing")))[0], 2)


class CliAndDemo(unittest.TestCase):
    def test_demo_data_is_deterministic_labelled_and_current(self):
        text = dg.to_jsonl(dg.demo_records())
        self.assertEqual(text, dg.to_jsonl(dg.demo_records()))
        records = dg.parse_lines(text.splitlines())
        self.assertTrue(all(r["note"] == dg.DEMO_LABEL for r in records))
        self.assertEqual((HERE / "sample.jsonl").read_text(), text)
        self.assertIn(text, (HERE / "index.html").read_text())

    def test_route_and_report(self):
        sample = str(HERE / "sample.jsonl")
        code, out, _ = cli("route", sample)
        self.assertEqual((code, len(out.splitlines())), (0, 120))
        code, out, _ = cli("report", sample, "--json")
        self.assertEqual((code, sum(json.loads(out)["routes"].values())), (0, 120))


@unittest.skipUnless(shutil.which("node"), "node not installed; browser parity not checked")
class BrowserParity(unittest.TestCase):
    def test_page_logic_matches_python(self):
        html = (HERE / "index.html").read_text()
        core = re.search(r'<script id="core">(.*?)</script>', html, re.S).group(1)
        records = dg.demo_records(300, seed=3) + [noul(p / 100, True) for p in range(101)]
        script = core + """
const rs = Gate.parse(require('fs').readFileSync(0, 'utf8'));
console.log(JSON.stringify({routes: rs.map(r => Gate.route(r, 0.9, 0.6)),
  cal: Gate.calibration(rs, 0.1)}));"""
        done = subprocess.run(["node", "-e", script], input=dg.to_jsonl(records),
                              capture_output=True, text=True, check=True)
        js = json.loads(done.stdout)
        python = [[r["route"], r["reason"]] for r in dg.route(records, 0.9, 0.6)]
        self.assertEqual(js["routes"], python)
        cal = dg.calibration(records)
        self.assertEqual([b["n"] for b in js["cal"]["bins"]], [b["n"] for b in cal["bins"]])
        self.assertAlmostEqual(js["cal"]["ece"], cal["ece"])


if __name__ == "__main__":
    unittest.main()
