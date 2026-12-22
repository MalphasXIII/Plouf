"""Plouf 0.4.0 — mesures locales sur le serveur Plouf."""

import argparse
import json
import statistics
import urllib.request
from pathlib import Path


def load(path):
    text = Path(path).read_text()
    data = text[text.index("{") :].rstrip()
    try:
        return json.JSONDecoder().raw_decode(data)[0]
    except json.JSONDecodeError as error:
        if error.pos != len(data):
            raise
        # Terminal selections can omit the final outer brace.
        return json.loads(data + "}")


def telemetry(a, b):
    def diff(x, y):
        values = {k: y[k] - x[k] for k in x}
        if any(v < 0 for v in values.values()):
            raise ValueError("Télémétrie réinitialisée")
        return values

    sources = {}
    for key, rows in a["sources"].items():
        depths = {i: diff(row, b["sources"][key][i]) for i, row in enumerate(rows)}
        sources[key] = {i: v for i, v in depths.items() if v["proposed"]}
    groups = {
        k: b[k] - a[k]
        for k in ("lookup_attempts", "lookup_changes", "seconds", "second_labels", "second_hits")
        if k in a and k in b
    }
    for key in ("adaptive", "multi"):
        if key in b:
            groups[key] = b[key]
    for name in ("widths", "phases"):
        groups[name] = {}
        for i, row in enumerate(a[name]):
            d = diff(row, b[name][i])
            if d["cycles"]:
                groups[name][i] = d
    hist = [y - x for x, y in zip(a["cycle_ms_ceil"], b["cycle_ms_ceil"], strict=True)]
    count = sum(hist)
    if not count or min(hist) < 0:
        raise ValueError("Aucun cycle mesuré ou histogramme réinitialisé")
    ms = sum(d["ms"] for d in groups["widths"].values())
    cumulative = 0
    quantiles = (50, 95, 99)
    index = 0
    for i, frequency in enumerate(hist):
        cumulative += frequency
        while cumulative * 100 >= quantiles[index] * count:
            groups[f"p{quantiles[index]}_ms"] = i if i < 256 else ">255"
            index += 1
            if index == len(quantiles):
                break
        if index == len(quantiles):
            break
    return dict(sources=sources, cycles=count, mean_ms=ms / count, **groups)


def measure(a, b):
    if a["instance"]["id"] != b["instance"]["id"]:
        raise ValueError("Le serveur a redémarré")

    def delta(x, y, key):
        d = y[key] - x[key]
        if d < 0:
            raise ValueError("Compteur réinitialisé ou ordre inversé " + key)
        return d

    def metric(key):
        return delta(a["metrics"], b["metrics"], key)

    ms = metric("decode_wall_ms")
    n = metric("decode_output_tokens")
    drafts = metric("drafted_tokens")
    if not ms or not n:
        raise ValueError("Aucun décodage mesurable")
    result = dict(
        tokens=n,
        tok_s=round(1000 * n / ms, 3),
        accept_pct=round(100 * metric("accepted_draft_tokens") / drafts, 3)
        if drafts
        else None,
        metal_errors=metric("metal_failures"),
        capacity_errors=metric("capacity_failures"),
    )
    if a.get("streamed_table") and b.get("streamed_table"):
        x, y = [s["streamed_table"]["decode"] for s in (a, b)]
        rows = delta(x, y, "unique_rows")
        result.update(
            ple_cache_bytes=b["streamed_table"]["cache_bytes"],
            ple_hit_pct=round(100 * delta(x, y, "hit_rows") / rows, 3)
            if rows
            else None,
            ple_stage_ms_per_token=round(
                delta(x["stage_ms"], y["stage_ms"], "total") / n, 5
            ),
        )
    if "plouf" in a and "plouf" in b:
        result["plouf"] = telemetry(a["plouf"], b["plouf"])
    return result


PORT = 8050


def request(route, payload=None, timeout=600):
    data = json.dumps(payload).encode() if payload else None
    req = urllib.request.Request(
        f"http://127.0.0.1:{PORT}/" + route, data, {"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=timeout) as response:
        return json.load(response)


def trial(prompt, **options):
    a = request("status")
    if a["active_requests"]:
        raise ValueError("Serveur occupé")
    response = request(
        "v1/chat/completions",
        dict(
            model=a["instance"]["model"],
            messages=[dict(role="user", content=prompt)],
            max_tokens=512,
            temperature=options.pop("temperature", 0),
            stream=False,
            **options,
        ),
    )
    b = request("status")
    if b["requests"]["submitted"] - a["requests"]["submitted"] != 1:
        raise ValueError("Requête concurrente détectée")
    result = measure(a, b)
    usage = response["usage"]
    if b["active_requests"] or abs(result["tokens"] - usage["completion_tokens"]) > 1:
        raise ValueError("Compteurs incompatibles avec une requête isolée")
    if result["metal_errors"] or result["capacity_errors"]:
        raise ValueError("Erreur Metal ou capacité insuffisante")
    return dict(
        result,
        prompt_tokens=usage["prompt_tokens"],
        verify=b.get("verify_rows"),
        model=b["instance"]["model"],
        context=b["maximum_context_tokens"],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--files", nargs=2, metavar=("AVANT", "APRES"))
    modes.add_argument("--bench", action="store_true")
    args = parser.parse_args()
    if args.files:
        print(json.dumps(measure(*map(load, args.files)), indent=2))
        return
    for name, prompt in [
        (
            "code",
            "Écris un module Python complet de cache LRU avec dix tests unitaires détaillés.",
        ),
        (
            "prose",
            "Explique en 1200 mots comment les océans régulent le climat avec des exemples.",
        ),
    ]:
        trial(prompt)
        runs = [trial(prompt) for _ in range(5)]
        print(
            json.dumps(
                dict(
                    profile=name,
                    runs=runs,
                    median_tok_s=statistics.median(r["tok_s"] for r in runs),
                ),
                indent=2,
            )
        )


if __name__ == "__main__":
    try:
        main()
    except (ValueError, KeyError, OSError) as exc:
        raise SystemExit(f"Mesure impossible — {exc}") from exc
