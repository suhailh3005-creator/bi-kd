#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
python_bin="${PYTHON_BIN:-python}"
data_root="${DATA_ROOT:-$repo_root/data}"
output_dir="${OUTPUT_DIR:-$repo_root/runs/cifar10_bi_kd}"
stage="${1:-stage1}"
if [[ $# -gt 0 ]]; then
	shift
fi
extra_args=("$@")

run_condition() {
	local condition="$1"
	local seed="$2"
	printf '\n=== %s, seed %s ===\n' "$condition" "$seed"
	"$python_bin" "$repo_root/src/train_bi_kd.py" \
		--data_root "$data_root" \
		--output_dir "$output_dir" \
		--condition "$condition" \
		--seed "$seed" \
		"${extra_args[@]}"
}

conditions=(clean_standard clean_filtered noisy_standard noisy_filtered)

case "$stage" in
	stage1)
		DATA_ROOT="$data_root" bash "$repo_root/scripts/download_cifar10_tfds_source.sh"
		for condition in "${conditions[@]}"; do
			run_condition "$condition" 42
		done
		printf '\nStage 1 complete. Review all four metrics.csv files before Stage 2.\n'
		printf 'Then run: STAGE1_VERIFIED=1 %s %s stage2 [trainer options...]\n' "$0" "${extra_args[*]}"
		;;
	stage2)
		if [[ "${STAGE1_VERIFIED:-0}" != 1 ]]; then
			printf 'Refusing Stage 2: set STAGE1_VERIFIED=1 only after reviewing Stage 1.\n' >&2
			exit 2
		fi
		for condition in "${conditions[@]}"; do
			stage1_csv="$output_dir/${condition}_seed42/metrics.csv"
			if [[ ! -f "$stage1_csv" ]] || ! grep -q ',final_test,' "$stage1_csv"; then
				printf 'Stage 1 output is incomplete: %s\n' "$stage1_csv" >&2
				exit 2
			fi
		done
		DATA_ROOT="$data_root" bash "$repo_root/scripts/download_cifar10_tfds_source.sh"
		for seed in 43 44; do
			for condition in "${conditions[@]}"; do
				run_condition "$condition" "$seed"
			done
		done
		"$python_bin" "$repo_root/scripts/summarize_bi_kd.py" --output_dir "$output_dir"
		;;
	*)
		printf 'Usage: %s [stage1|stage2] [trainer options...]\n' "$0" >&2
		exit 2
		;;
esac