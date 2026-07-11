"""Run RQ1 + RQ2 for ONE sentence encoder (robustness driver).

Usage:
  ENC=sentence-transformers/all-MiniLM-L6-v2 .venv/bin/python src/run_all.py
  ENC=thenlper/gte-base                       .venv/bin/python src/run_all.py
Writes tables/results_<encoder>.json
"""
from __future__ import annotations

import json
import os
import sys

import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.embed.encode import load_encoder  # noqa: E402
from src.eval.rq1 import run_rq1  # noqa: E402
from src.eval.rq2 import run_rq2  # noqa: E402


def main():
    cfg = yaml.safe_load(open(os.path.join(ROOT, "config", "config.yaml")))
    enc_name = os.environ.get("ENC", cfg["embed"]["encoders"][0])
    print(f"=== encoder = {enc_name} ===")
    encoder, dev = load_encoder(enc_name, cfg["embed"]["device"])
    print(f"device = {dev}")

    res = {"encoder": enc_name, "device": dev}
    res["rq1"] = run_rq1(encoder, cfg)
    res["rq2"] = run_rq2(encoder, cfg)

    safe = enc_name.replace("/", "_")
    out = os.path.join(ROOT, "tables", f"results_{safe}.json")
    os.makedirs(os.path.join(ROOT, "tables"), exist_ok=True)
    json.dump(res, open(out, "w"), indent=2)
    print("\n" + json.dumps(res, indent=2))
    print("-> ", out)


if __name__ == "__main__":
    main()
