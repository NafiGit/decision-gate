#!/usr/bin/env python3
"""decision-gate: route typed model answers to accept / review / reject.

Works on a JSONL file of answers that a model already produced. It runs no model.
"""
import argparse
import json
import math
import random
import sys

ROUTES = ("accept", "review", "reject")
SWEEP = (0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 0.99)
DEMO_LABEL = "synthetic demo data"


class InputError(ValueError):
    """Bad input. The message names the line when there is one."""


def _number(value, name, unit=False):
    ok = isinstance(value, (int, float)) and not isinstance(value, bool)
    if ok:
        try:
            ok = math.isfinite(value)
        except OverflowError:
            ok = False
    if not ok:
        raise InputError(f"'{name}' must be a finite number")
    if unit and not 0 <= value <= 1:
        raise InputError(f"'{name}' must be between 0 and 1, got {value}")
    return value


def validate(rec):
    """Check one decoded record. Raises InputError, returns the record."""
    if not isinstance(rec, dict):
        raise InputError("record must be a JSON object")
    if not isinstance(rec.get("id"), str) or not rec["id"]:
        raise InputError("'id' must be a non-empty string")
    kind, gold = rec.get("type"), rec.get("gold")
    if kind == "choice":
        choice = rec.get("choice")
        if not isinstance(choice, str) or not choice:
            raise InputError("'choice' must be a non-empty string")
        _number(rec.get("confidence"), "confidence", unit=True)
        probs = rec.get("probabilities")
        if probs is not None:
            if not isinstance(probs, dict):
                raise InputError("'probabilities' must be an object")
            for label, p in probs.items():
                _number(p, f"probabilities.{label}", unit=True)
            if choice not in probs:
                raise InputError("'probabilities' has no entry for the chosen label")
            total = sum(probs.values())
            if abs(total - 1) > 0.02:
                raise InputError(f"'probabilities' must sum to 1, got {total:.4f}")
        if gold is not None and not isinstance(gold, str):
            raise InputError("'gold' for a choice must be a string")
    elif kind == "noul":
        _number(rec.get("noul"), "noul", unit=True)
        if gold is not None and not isinstance(gold, bool):
            raise InputError("'gold' for a noul must be true or false")
    elif kind == "score":
        _number(rec.get("score"), "score")
        _number(rec.get("confidence"), "confidence", unit=True)
        if gold is not None:
            _number(gold, "gold")
    else:
        raise InputError("'type' must be 'choice', 'noul' or 'score'")
    return rec


def _reject_constant(name):
    raise InputError(f"{name} is not valid JSON")


def parse_lines(lines):
    """Parse an iterable of str or bytes lines. Blank lines are skipped."""
    records = []
    for number, line in enumerate(lines, 1):
        try:
            if isinstance(line, bytes):
                line = line.decode("utf-8")
            if number == 1:
                line = line.lstrip("\ufeff")
            if not line.strip():
                continue
            rec = json.loads(line, parse_constant=_reject_constant)
            records.append(validate(rec))
        except json.JSONDecodeError as exc:
            raise InputError(f"line {number}: invalid JSON: {exc.msg}") from None
        except (ValueError, RecursionError) as exc:
            raise InputError(f"line {number}: {exc}") from None
    if not records:
        raise InputError("no records in input")
    return records


def load(path):
    """Read a JSONL file, or stdin when path is '-'."""
    if path == "-":
        return parse_lines(sys.stdin.buffer)
    with open(path, "rb") as handle:
        return parse_lines(handle)


def confidence(rec):
    """Confidence in the answer given. For noul that is max(p, 1 - p)."""
    if rec["type"] == "noul":
        value = max(rec["noul"], 1 - rec["noul"])
    else:
        value = rec["confidence"]
    # Rounding stops float noise (1 - p) from flipping an exact boundary.
    return round(float(value), 12)


def is_correct(rec, tolerance=0.1):
    """True or False when gold exists, otherwise None."""
    gold = rec.get("gold")
    if gold is None:
        return None
    if rec["type"] == "choice":
        return rec["choice"] == gold
    if rec["type"] == "noul":
        return (rec["noul"] >= 0.5) == gold
    return round(abs(rec["score"] - gold), 12) <= tolerance


def check_thresholds(accept, review):
    if not 0 <= review <= accept <= 1:
        raise InputError(
            f"thresholds need 0 <= review <= accept <= 1, got review={review} accept={accept}")


def _plain(value):
    """Print 1.0 as 1, so reasons match the ones index.html writes."""
    return int(value) if value == int(value) else value


def route_one(rec, accept, review):
    conf = confidence(rec)
    c, a, r = _plain(conf), _plain(accept), _plain(review)
    if conf >= accept:
        return "accept", f"confidence {c} >= accept {a}"
    if conf >= review:
        return "review", f"review {r} <= confidence {c} < accept {a}"
    return "reject", f"confidence {c} < review {r}"


def route(records, accept, review):
    """Return copies of the records with 'route' and 'reason' added."""
    check_thresholds(accept, review)
    out = []
    for rec in records:
        name, reason = route_one(rec, accept, review)
        out.append({**rec, "route": name, "reason": reason})
    return out


def _mean(values):
    return sum(values) / len(values) if values else None


def calibration(records, tolerance=0.1, bins=10):
    """Equal-width confidence bins and expected calibration error (ECE)."""
    buckets = [[] for _ in range(bins)]
    for rec in records:
        correct = is_correct(rec, tolerance)
        if correct is not None:
            conf = confidence(rec)
            buckets[min(int(conf * bins), bins - 1)].append((conf, correct))
    total = sum(len(b) for b in buckets)
    table, ece = [], 0.0
    for i, bucket in enumerate(buckets):
        mean_conf = _mean([c for c, _ in bucket])
        accuracy = _mean([float(k) for _, k in bucket])
        if bucket:
            ece += len(bucket) / total * abs(accuracy - mean_conf)
        table.append({"low": i / bins, "high": (i + 1) / bins, "n": len(bucket),
                      "confidence": mean_conf, "accuracy": accuracy})
    return {"n": total, "ece": ece if total else None, "bins": table}


def brier(records):
    """Brier scores, kept separate because the two scales differ.

    noul: mean (p - y)^2, range 0 to 1.
    choice: mean sum over labels of (p_k - y_k)^2, range 0 to 2.
    """
    noul, choice = [], []
    for rec in records:
        gold = rec.get("gold")
        if gold is None:
            continue
        if rec["type"] == "noul":
            noul.append((rec["noul"] - float(gold)) ** 2)
        elif rec["type"] == "choice" and rec.get("probabilities") is not None:
            probs = rec["probabilities"]
            labels = set(probs) | {gold}
            choice.append(sum((probs.get(k, 0) - (k == gold)) ** 2 for k in labels))
    return {"noul": {"n": len(noul), "score": _mean(noul)},
            "choice": {"n": len(choice), "score": _mean(choice)}}


def summarize(records, threshold, tolerance=0.1):
    """Coverage and accuracy of everything at or above one accept threshold."""
    accepted = [r for r in records if confidence(r) >= threshold]
    graded = [c for c in (is_correct(r, tolerance) for r in accepted) if c is not None]
    return {"threshold": threshold, "accepted": len(accepted),
            "coverage": len(accepted) / len(records) if records else None,
            "graded": len(graded), "errors": graded.count(False),
            "accuracy": _mean([float(c) for c in graded])}


def sweep(records, thresholds=SWEEP, tolerance=0.1):
    return [summarize(records, t, tolerance) for t in thresholds]


def report(records, accept=0.9, review=0.6, tolerance=0.1):
    check_thresholds(accept, review)
    graded = [c for c in (is_correct(r, tolerance) for r in records) if c is not None]
    routed = route(records, accept, review)
    errors = [abs(r["score"] - r["gold"]) for r in records
              if r["type"] == "score" and r.get("gold") is not None]
    return {
        "records": len(records),
        "graded": len(graded),
        "accuracy": _mean([float(c) for c in graded]),
        "accept": accept,
        "review": review,
        "tolerance": tolerance,
        "routes": {n: sum(r["route"] == n for r in routed) for n in ROUTES},
        "accepted": summarize(records, accept, tolerance),
        "calibration": calibration(records, tolerance),
        "calibration_by_type": {
            kind: {k: v for k, v in calibration(
                [r for r in records if r["type"] == kind], tolerance).items() if k != "bins"}
            for kind in ("choice", "noul", "score")
            if any(r["type"] == kind for r in records)},
        "brier": brier(records),
        "score_mae": {"n": len(errors), "value": _mean(errors)},
        "sweep": sweep(records, tolerance=tolerance),
    }


def _pct(value):
    return "n/a" if value is None else f"{value * 100:.1f}%"


def _dec(value):
    return "n/a" if value is None else f"{value:.4f}"


def format_report(data):
    acc = data["accepted"]
    lines = [
        f"records: {data['records']}   with gold: {data['graded']}   "
        f"accuracy (all with gold): {_pct(data['accuracy'])}",
        f"routes at accept={data['accept']} review={data['review']}: "
        + "  ".join(f"{n}={data['routes'][n]}" for n in ROUTES),
        f"accepted: coverage {_pct(acc['coverage'])}, accuracy {_pct(acc['accuracy'])} "
        f"({acc['errors']} wrong of {acc['graded']} with gold)",
        f"ECE (10 bins): {_dec(data['calibration']['ece'])}   "
        + "  ".join(f"{k}={_dec(v['ece'])} (n={v['n']})"
                    for k, v in data["calibration_by_type"].items()),
        "Brier: " + "  ".join(f"{k}={_dec(v['score'])} (n={v['n']})"
                              for k, v in data["brier"].items()),
        f"score MAE: {_dec(data['score_mae']['value'])} (n={data['score_mae']['n']}, "
        f"a score counts as correct within {data['tolerance']})",
        "",
        "calibration bins",
        "  confidence     n  mean conf  accuracy",
    ]
    for b in data["calibration"]["bins"]:
        if b["n"]:
            lines.append(f"  {b['low']:.1f} to {b['high']:.1f} {b['n']:5d}  "
                         f"{_pct(b['confidence']):>9}  {_pct(b['accuracy']):>8}")
    lines += ["", "threshold sweep (accept when confidence >= threshold)",
              "  threshold  accepted  coverage  accuracy  wrong"]
    for row in data["sweep"]:
        lines.append(f"  {row['threshold']:9.2f}  {row['accepted']:8d}  "
                     f"{_pct(row['coverage']):>8}  {_pct(row['accuracy']):>8}  "
                     f"{row['errors']:5d}")
    return "\n".join(lines)


def demo_records(count=120, seed=7):
    """Synthetic records, deliberately a bit overconfident. Not model output."""
    rng = random.Random(seed)
    labels = ["returns", "billing", "shipping"]
    records = []
    for i in range(count):
        kind = ("choice", "noul", "score")[i % 3]
        conf = round(1 - 0.5 * rng.random() ** 1.7, 3)
        right = rng.random() < conf - 0.12 * (1 - conf) * 2
        rec = {"id": f"demo-{i + 1:03d}", "type": kind}
        if kind == "choice":
            pick = rng.randrange(3)
            others = [x for x in range(3) if x != pick]
            top = round(max(conf, 0.5), 3)
            second = round((1 - top) * (0.5 + 0.4 * rng.random()), 3)
            probs = {labels[pick]: top, labels[others[0]]: second,
                     labels[others[1]]: round(1 - top - second, 3)}
            rec.update(choice=labels[pick], confidence=conf, probabilities=probs)
            gold = labels[pick] if right else labels[others[0]]
        elif kind == "noul":
            yes = rng.random() < 0.5
            rec["noul"] = conf if yes else round(1 - conf, 3)
            gold = yes if right else not yes
        else:
            score = round(0.2 + 0.6 * rng.random(), 2)
            rec.update(score=score, confidence=conf)
            offset = 0.05 * rng.random() if right else 0.15 + 0.05 * rng.random()
            gold = round(score + (offset if score < 0.5 else -offset), 2)
        if i % 17 != 16:  # leave a few unlabelled, as real logs would
            rec["gold"] = gold
        rec["note"] = DEMO_LABEL
        records.append(rec)
    return records


def to_jsonl(records):
    return "".join(json.dumps(r) + "\n" for r in records)


def build_parser():
    parser = argparse.ArgumentParser(
        prog="decision_gate.py",
        description="Route typed model answers to accept, review or reject.")
    sub = parser.add_subparsers(dest="command", required=True)
    for name, helptext in (("route", "write JSONL with route and reason added"),
                           ("report", "accuracy, calibration and threshold sweep")):
        p = sub.add_parser(name, help=helptext)
        p.add_argument("input", help="JSONL file, or - for stdin")
        p.add_argument("--accept", type=float, default=0.9, help="default 0.9")
        p.add_argument("--review", type=float, default=0.6, help="default 0.6")
        if name == "route":
            p.add_argument("-o", "--output", help="output file (default stdout)")
        else:
            p.add_argument("--tolerance", type=float, default=0.1,
                           help="a score is correct within this distance of gold (default 0.1)")
            p.add_argument("--json", action="store_true", help="machine readable output")
    p = sub.add_parser("demo-data", help="write a synthetic sample file")
    p.add_argument("-o", "--output", default="sample.jsonl", help="default sample.jsonl")
    p.add_argument("--count", type=int, default=120)
    p.add_argument("--seed", type=int, default=7)
    return parser


def _write(path, text):
    if path is None:
        sys.stdout.write(text)
    else:
        with open(path, "w", encoding="utf-8") as handle:
            handle.write(text)


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        if args.command == "demo-data":
            if args.count < 1:
                raise InputError("--count must be at least 1")
            _write(args.output, to_jsonl(demo_records(args.count, args.seed)))
            print(f"wrote {args.count} records of {DEMO_LABEL} to {args.output}", file=sys.stderr)
            return 0
        check_thresholds(args.accept, args.review)
        records = load(args.input)  # validate everything before writing anything
        if args.command == "route":
            _write(args.output, to_jsonl(route(records, args.accept, args.review)))
        else:
            if not (math.isfinite(args.tolerance) and args.tolerance >= 0):
                raise InputError("--tolerance must be a number >= 0")
            data = report(records, args.accept, args.review, args.tolerance)
            print(json.dumps(data, indent=2) if args.json else format_report(data))
    except (InputError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
