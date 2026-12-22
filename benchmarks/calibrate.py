"""Comparaison locale des moteurs, avec redémarrages et mesures appariées."""

import argparse
import contextlib
import itertools
import json
import os
import signal
import socket
import statistics
import subprocess
import sys
import time
import urllib.error
from pathlib import Path

import bench

ROOT = Path(__file__).resolve().parents[1]
MODEL = Path.home() / ".omlx/models/Jundot/Qwen4-35B-A3B-oQ3h-mtp"
PROFILES = {
    "code": ("Écris un module Python de cache LRU et dix tests détaillés.", {}),
    "fr": ("Explique en 1200 mots la régulation du climat par les océans.", {}),
    "json": (
        "Renvoie un objet JSON avec 40 villes, leur pays et leurs coordonnées.",
        {"response_format": {"type": "json_object"}},
    ),
    "agent": (
        "Simule un plan de refactorisation de 30 modules Python. Pour chacun répète "
        "les rubriques fichier, fonction, tests, résultat et prochaine action.",
        {},
    ),
}
MODES = {
    "base": (0, "auto"),
    "adaptive": (1, "auto"),
    "all": (0, "all"),
    "multi": (0, "auto"),
    "combined": (1, "auto"),
}


@contextlib.contextmanager
def server(mode, model):
    adaptive, verify = MODES[mode]
    multi = mode in ("multi", "combined")
    with socket.socket() as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(("127.0.0.1", bench.PORT))
    cmd = [
        "./plouf",
        "serve",
        "--model",
        "local/" + model.name,
        "--model-dir",
        str(model),
        "--host",
        "127.0.0.1",
        "--port",
        str(bench.PORT),
        "--max-memory",
        "24G",
        "--max-context",
        "256K",
        "--max-concurrent-requests",
        "1",
        "--verify-rows",
        verify,
    ]
    env = dict(
        os.environ,
        PLOUF_STATS="1",
        PLOUF_ADAPTIVE=str(adaptive),
        PLOUF_MULTI=str(int(multi)),
    )
    proc = subprocess.Popen(
        cmd, cwd=ROOT, env=env, start_new_session=True, stdout=sys.stderr
    )
    try:
        until = time.monotonic() + 1200
        while proc.poll() is None and time.monotonic() < until:
            try:
                status = bench.request("status", timeout=5)
            except (urllib.error.URLError, TimeoutError, ConnectionError):
                time.sleep(2)
                continue
            if status.get("instance"):
                if (
                    status.get("plouf", {}).get("adaptive") != bool(adaptive)
                    or status["plouf"].get("multi") != multi
                    or status.get("verify_rows") != verify
                    or status["maximum_context_tokens"] != 262144
                    or status.get("streamed_experts")
                ):
                    raise ValueError(
                        "Profil inattendu, vérifier le binaire, le contexte et les experts"
                    )
                break
            time.sleep(2)
        else:
            raise RuntimeError("Échec du lancement de Plouf")
        yield
    finally:
        if proc.poll() is None:
            os.killpg(proc.pid, signal.SIGTERM)
            try:
                proc.wait(timeout=45)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()


def settings(temp, thinking):
    return dict(
        temperature=temp,
        enable_thinking=thinking != "off",
        thinking_token_budget=128 if thinking == "128" else -1,
    )


def summarize(rows):
    rates = {}
    for r in rows:
        key = (r["profile"], r["temperature"], r["thinking"])
        rates.setdefault(key, {}).setdefault(r["mode"], []).append(r["tok_s"])
    for key, modes in rates.items():
        med = {m: statistics.median(v) for m, v in modes.items()}
        yield dict(
            profile=key[0],
            temperature=key[1],
            thinking=key[2],
            median_tok_s=med,
            delta_pct={
                m: round(100 * (v / med["base"] - 1), 2) for m, v in med.items()
            },
            fastest=max(med, key=med.get),
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8050)
    parser.add_argument("--model", type=Path, default=MODEL)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--profiles", nargs="+", choices=PROFILES, default=list(PROFILES)
    )
    parser.add_argument(
        "--compare", nargs="+", choices=list(MODES)[1:], default=["multi"]
    )
    parser.add_argument("--grid", action="store_true")
    parser.add_argument("--reverse", action="store_true")
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("Port invalide")
    bench.PORT = args.port
    modes = ["base", *args.compare]
    if args.reverse:
        modes.reverse()
    if args.runs < 1 or len(set(modes)) != len(modes):
        parser.error("Nombre de répétitions ou de modes incorrect")
    cells = list(
        itertools.product(
            args.profiles,
            [0, 0.2, 0.4, 0.7] if args.grid else [0],
            ["off", "free", "128"] if args.grid else ["off"],
        )
    )
    print(
        modes,
        len(modes) * len(cells) * (1 + args.runs),
        "requêtes avec échauffement",
        file=sys.stderr,
    )
    if args.dry_run:
        return
    if not args.model.is_dir():
        parser.error("Modèle local introuvable")
    rows = []
    with args.out.open("x", encoding="utf-8") as out:
        for mode in modes:
            with server(mode, args.model.resolve()):
                for profile, temp, thinking in cells:
                    prompt, extra = PROFILES[profile]
                    for seed in range(args.runs + 1):
                        row = bench.trial(
                            prompt, seed=seed, **settings(temp, thinking), **extra
                        )
                        if seed:
                            row.update(
                                mode=mode,
                                seed=seed,
                                profile=profile,
                                temperature=temp,
                                thinking=thinking,
                            )
                            rows.append(
                                {
                                    k: row[k]
                                    for k in (
                                        "profile",
                                        "temperature",
                                        "thinking",
                                        "mode",
                                        "tok_s",
                                    )
                                }
                            )
                            print(json.dumps(row), file=out, flush=True)
    print(json.dumps(list(summarize(rows)), indent=2))


if __name__ == "__main__":
    main()
