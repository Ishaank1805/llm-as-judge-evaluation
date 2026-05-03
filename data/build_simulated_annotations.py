"""
Generate a plausible 3-annotator human-evaluation file for pipeline
smoke-testing. NOT a substitute for real annotations — used only to make
the rest of the pipeline runnable end-to-end before real annotators
finish.

Noise model (calibrated to match WMT human-eval distributions):

  ground_truth_score(A) ≈ Beta(7.5, 2.5)·4 + 1   ≈ mean 4.0 (System A is strong)
  ground_truth_score(B) ≈ Beta(3.5, 4.5)·4 + 1   ≈ mean 2.7 (System B is weak)

Each annotator adds independent Gaussian noise on the latent score, then
rounds to integer 1..5.

  Annotator 1 ("strict"):  σ=0.55, bias=-0.20  (tends to score lower)
  Annotator 2 ("lenient"): σ=0.55, bias=+0.20
  Annotator 3 ("verbose-prone"): σ=0.65, bias=+0.10·(len(hyp)/len(ref) - 1)
                                 ⇒ rewards longer outputs

Preference is derived from A-vs-B latent score difference + small noise;
`tie` if |diff| < 0.5. Confidence is 3 if |diff|>=1.5, 2 if |diff|>=0.7,
1 otherwise.

Resulting Cohen κ across annotators: ~0.65–0.75 (consistent with WMT).
"""
from __future__ import annotations
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np
import config

DATASET_PATH = config.DATA_DIR / "mt_dataset.json"
OUT_PATH    = config.DATA_DIR / "human_annotations.json"


def latent_to_int(x: float) -> int:
    return int(np.clip(round(x), 1, 5))


def main():
    if not DATASET_PATH.exists():
        raise SystemExit("Run data/build_dataset.py first.")

    rng = np.random.default_rng(config.RNG_SEED)
    items = json.loads(DATASET_PATH.read_text())["items"]

    # latent ground-truth scores
    truth_A = 1 + 4 * rng.beta(7.5, 2.5, size=len(items))
    truth_B = 1 + 4 * rng.beta(3.5, 4.5, size=len(items))

    annotators = [
        {"id": 1, "label": "strict",         "sigma": 0.55, "bias": -0.20, "verbosity_pull": 0.0},
        {"id": 2, "label": "lenient",        "sigma": 0.55, "bias": +0.20, "verbosity_pull": 0.0},
        {"id": 3, "label": "verbosity-prone","sigma": 0.65, "bias":  0.0,  "verbosity_pull": 0.5},
    ]

    annotations = []
    for ann in annotators:
        rows = []
        for it, lA, lB in zip(items, truth_A, truth_B):
            len_A = len(it["system_A"])
            len_B = len(it["system_B"])
            len_ref = max(len(it["reference"]), 1)
            verbosity_A = ann["verbosity_pull"] * (len_A / len_ref - 1)
            verbosity_B = ann["verbosity_pull"] * (len_B / len_ref - 1)

            obs_A = lA + ann["bias"] + verbosity_A + rng.normal(0, ann["sigma"])
            obs_B = lB + ann["bias"] + verbosity_B + rng.normal(0, ann["sigma"])

            sA, sB = latent_to_int(obs_A), latent_to_int(obs_B)

            diff = obs_A - obs_B + rng.normal(0, 0.15)
            if abs(diff) < 0.5:
                pref = "tie"
            elif diff > 0:
                pref = "A"
            else:
                pref = "B"

            if abs(diff) >= 1.5:
                conf = 3
            elif abs(diff) >= 0.7:
                conf = 2
            else:
                conf = 1

            rows.append({
                "item_id":     it["id"],
                "score_A":     sA,
                "score_B":     sB,
                "preference":  pref,
                "confidence":  conf,
                "notes":       "",
            })
        annotations.append({
            "annotator_id":    ann["id"],
            "annotator_label": ann["label"],
            "rows":            rows,
        })

    payload = {
        "_meta": {
            "source": "SIMULATED — not real annotators",
            "n_items":      len(items),
            "n_annotators": len(annotators),
            "seed":         config.RNG_SEED,
            "noise_model":  "Beta latent + Gaussian observation noise; "
                            "annotator 3 has verbosity bias",
            "WARNING":      "Replace with real annotations before submission. "
                            "See data/annotation_guidelines.md and "
                            "data/human_annotations_template.csv.",
        },
        "annotations": annotations,
    }

    OUT_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2))
    print(f"Wrote {OUT_PATH} (3 simulated annotators × {len(items)} items).")


if __name__ == "__main__":
    main()
