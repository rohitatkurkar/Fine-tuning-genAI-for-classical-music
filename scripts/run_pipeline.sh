#!/usr/bin/env bash
# run_pipeline.sh
# ─────────────────────────────────────────────────────────────
# End-to-end pipeline: download → preprocess → train → evaluate
#
# Usage:
#   bash scripts/run_pipeline.sh           # full pipeline
#   bash scripts/run_pipeline.sh --quick   # quick test (10 concerts)
# ─────────────────────────────────────────────────────────────

set -euo pipefail

# ── Defaults ──────────────────────────────────────────────────
QUICK=false
MAX_CONCERTS=""
CONFIG="configs/train_small.yaml"
DATA_CONFIG="configs/data.yaml"
EVAL_PROMPTS="configs/eval_prompts.txt"
OUTPUT_DIR="outputs/small_v1"
CHECKPOINT="outputs/small_v1/checkpoints/best.pt"

# ── Parse flags ───────────────────────────────────────────────
for arg in "$@"; do
  case $arg in
    --quick)
      QUICK=true
      MAX_CONCERTS="--max_concerts 10"
      ;;
    --config)
      CONFIG="$2"
      shift
      ;;
    *)
      ;;
  esac
done

echo "============================================================"
echo " MusicGen Raga Fine-Tuning Pipeline"
echo " Quick mode: $QUICK"
echo "============================================================"

# ── Step 0: Check environment ─────────────────────────────────
echo ""
echo "[0/5] Checking environment …"
python -c "import torch; print(f'  PyTorch {torch.__version__} | CUDA: {torch.cuda.is_available()}')"
python -c "import audiocraft; print('  audiocraft ✓')"
python -c "import librosa; print(f'  librosa {librosa.__version__} ✓')"
echo ""

# ── Step 1: Download Saraga ────────────────────────────────────
echo "[1/5] Downloading Saraga dataset …"
python data/download_saraga.py \
    --output data/raw/saraga \
    --subset both \
    $MAX_CONCERTS

echo ""

# ── Step 2: Preprocess ────────────────────────────────────────
echo "[2/5] Pre-processing audio (resample → chunk → tokenise) …"
python data/preprocess.py --config "$DATA_CONFIG"

echo ""

# ── Step 3: Fine-tune ─────────────────────────────────────────
echo "[3/5] Fine-tuning MusicGen with adapter modules …"
python src/trainer.py --config "$CONFIG"

echo ""

# ── Step 4: Generate comparison samples ───────────────────────
echo "[4/5] Generating comparison audio (pretrained vs fine-tuned) …"
python src/generate.py \
    --mode compare \
    --checkpoint "$CHECKPOINT" \
    --prompts_file "$EVAL_PROMPTS" \
    --output_dir "$OUTPUT_DIR/comparison" \
    --duration 8.0 \
    --cfg_coef 3.5

echo ""

# ── Step 5: Evaluate ──────────────────────────────────────────
echo "[5/5] Running quantitative evaluation …"
python src/evaluate.py \
    --real_dir      data/saraga/test \
    --baseline_dir  "$OUTPUT_DIR/comparison/pretrained" \
    --finetuned_dir "$OUTPUT_DIR/comparison/finetuned" \
    --raga yaman \
    --save_csv      "$OUTPUT_DIR/eval_results.csv"

echo ""
echo "============================================================"
echo " Pipeline complete!"
echo " Checkpoints : $OUTPUT_DIR/checkpoints/"
echo " Audio samples: $OUTPUT_DIR/comparison/"
echo " Metrics CSV  : $OUTPUT_DIR/eval_results.csv"
echo "============================================================"
