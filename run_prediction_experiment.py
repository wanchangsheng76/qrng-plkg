"""
Fig 4: Transformer Prediction Attack on PRNG vs. QRNG

Honest experiment:
  E1 — 8-bit LCG (256 states, period 256, gradient-learnable)
  E2 — 16-bit MT (65536 states, gradient-resistant, MLE-breakable via Fig.8)
  E3 — QRNG (real quantum data, information-theoretically unlearnable)

Target: cos(2π·r_t), 1D regression.  Baseline MSE = 0.5 (predict mean=0).
Training: first 10K rounds.  Testing: next 5K rounds (temporal split).
"""
import numpy as np
import json
from pathlib import Path

import config as cfg
from prediction_attack import prepare_sequences, TransformerPredictor, train_predictor

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

PRNG_SEED     = 42
LOOKBACK      = 20
HORIZON       = 1
T_TRAIN       = 10_000
T_TEST        =  5_000
EPOCHS        = 50
BATCH_SIZE    = 64
LR            = 1e-3
INPUT_DIM     = 1

FIG_DIR       = Path(__file__).resolve().parent / "paper_figures"
FIG_DIR.mkdir(exist_ok=True)
RESULTS_FILE  = FIG_DIR / "fig4_prediction_results.json"


def generate_sequence(source: str) -> np.ndarray:
    T = T_TRAIN + T_TEST
    if source == "prng_8bit_lcg":
        raw = cfg.generate_prng_lcg(PRNG_SEED, T, bits=8)
    elif source == "prng_16bit_mt":
        raw = cfg.generate_prng_mt(PRNG_SEED, T, seed_bits=16)
    elif source == "qrng":
        qrng_path = Path(cfg.QRNG_FILE)
        n_needed = 2 * T + 1000
        n_ints = qrng_path.stat().st_size // 4
        raw_data = np.fromfile(cfg.QRNG_FILE, dtype=np.uint32,
                               count=min(n_ints, n_needed))
        raw = np.zeros(T)
        for t in range(T):
            u64 = np.uint64(raw_data[2*t]) << 32 | np.uint64(raw_data[2*t+1])
            raw[t] = (u64 & 0xFFFFFFFFFFFF) / 0xFFFFFFFFFFFF
    else:
        raise ValueError(f"Unknown source: {source}")
    return np.cos(2.0 * np.pi * raw).reshape(-1, 1)


def run_config(name: str, source: str) -> dict:
    print(f"\n{'='*50}\n  {name}\n{'='*50}")
    seq = generate_sequence(source)
    X_train, y_train = prepare_sequences(seq[:T_TRAIN],  LOOKBACK, HORIZON)
    X_test,  y_test  = prepare_sequences(seq[T_TRAIN:], LOOKBACK, HORIZON)
    baseline = float(np.mean(y_test ** 2))
    print(f"  Samples: train={X_train.shape[0]}  test={X_test.shape[0]}")
    print(f"  Baseline (predict 0): MSE = {baseline:.4f}")

    model = TransformerPredictor(INPUT_DIM)
    history = train_predictor(model, X_train, y_train, X_test, y_test,
                              epochs=EPOCHS, batch_size=BATCH_SIZE, lr=LR)
    final_mse = float(history['test_mse'][-1])
    best_mse  = float(min(history['test_mse']))
    print(f"  Transformer final MSE: {final_mse:.6f}  "
          f"best: {best_mse:.6f} (epoch {np.argmin(history['test_mse'])+1})")

    return {
        "test_mse": [round(v, 6) for v in history['test_mse'].tolist()],
        "final_mse": round(final_mse, 6),
        "best_mse":  round(best_mse, 6),
        "baseline":  round(baseline, 6),
    }


def plot_results(all_results: dict):
    fig, ax = plt.subplots(1, 1, figsize=(8, 4.2))
    epochs = np.arange(1, EPOCHS + 1)

    specs = [
        ("E1 (8b LCG)",   "black", "-",  1.5,
         "E1 — 8-bit LCG (256 states, gradient-learnable)"),
        ("E2 (16b MT)",   "blue",  "-",  1.2,
         "E2 — 16-bit MT (grad.-resistant; breakable via MLE, Fig. 8)"),
        ("E3 (QRNG)",     "red",   "-",  1.2,
         "E3 — QRNG (information-theoretically unlearnable, Thm. 3B)"),
    ]
    for cfg_name, color, ls, lw, label_text in specs:
        if cfg_name in all_results:
            ax.plot(epochs, all_results[cfg_name]["test_mse"],
                    color=color, linestyle=ls, linewidth=lw,
                    label=label_text, alpha=0.85)

    ax.axhline(y=0.5, color="dimgray", linestyle=":", linewidth=0.8,
               alpha=0.7, label="random guessing baseline (MSE = 0.5)")

    ax.set_xlabel("Training epoch", fontsize=10)
    ax.set_ylabel("Test MSE", fontsize=10)
    ax.set_title("Transformer Prediction Attack — MSE Convergence", fontsize=11)
    ax.legend(fontsize=7.5, loc="upper right", ncol=1, framealpha=0.85)
    ax.set_yscale("log")
    ax.set_ylim(3e-3, 1.5)
    ax.grid(True, alpha=0.2)
    fig.tight_layout()

    pdf_path = FIG_DIR / "fig4_prediction_mse.pdf"
    fig.savefig(pdf_path, dpi=200, bbox_inches="tight")
    print(f"\nFigure saved: {pdf_path}")
    fig.savefig(FIG_DIR / "fig4_prediction_mse.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def main():
    print("=== Fig 4: Transformer Prediction Attack (PRNG vs QRNG) ===\n")

    configs = [
        ("E1 (8b LCG)", "prng_8bit_lcg"),
        ("E2 (16b MT)", "prng_16bit_mt"),
        ("E3 (QRNG)",   "qrng"),
    ]
    results = {}
    for name, src in configs:
        results[name] = run_config(name, src)

    with open(RESULTS_FILE, "w") as f:
        json.dump(results, f, indent=2)

    plot_results(results)

    print(f"\n{'='*50}")
    print("  SUMMARY")
    print(f"{'='*50}")
    for cfg_name, d in results.items():
        bl = d["baseline"]
        fm = d["final_mse"]
        print(f"  {cfg_name}:  baseline={bl:.4f}  final={fm:.4f}  "
              f"ratio={fm/bl:.2f}")
    print(f"\nRaw results: {RESULTS_FILE}")


if __name__ == "__main__":
    main()
