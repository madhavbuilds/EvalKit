#!/bin/bash

set -euo pipefail

MODEL=""
LANGUAGE="all"
OUTPUT="leaderboard/results.json"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --model)
      MODEL="$2"
      shift 2
      ;;
    --language)
      LANGUAGE="$2"
      shift 2
      ;;
    --output)
      OUTPUT="$2"
      shift 2
      ;;
    *)
      echo "Unknown argument: $1"
      exit 1
      ;;
  esac
done

if [[ -z "$MODEL" ]]; then
  echo "Usage: ./scripts/run_eval.sh --model sarvam|llama|gpt4o|ollama --language all|hindi|gujarati --output results.json"
  exit 1
fi

if [[ -f ".venv/bin/activate" ]]; then
  source .venv/bin/activate
fi

if [[ -f ".env" ]]; then
  set -a
  source .env
  set +a
fi

python -m evalkit.runner --model "$MODEL" --language "$LANGUAGE" --output "$OUTPUT"
