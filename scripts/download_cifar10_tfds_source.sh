#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
data_root="${DATA_ROOT:-$repo_root/data}"
archive_url='https://www.cs.toronto.edu/~kriz/cifar-10-binary.tar.gz'
archive_sha256='c4a38c50a1bc5f3a1c5537f2155ab9d68f9f25eb1ed8d9ddda3db29a59bca1dd'
binary_root="$data_root/cifar-10-batches-bin"

mkdir -p "$data_root"
if [[ -f "$binary_root/data_batch_1.bin" && -f "$binary_root/data_batch_2.bin" && \
	-f "$binary_root/data_batch_3.bin" && -f "$binary_root/data_batch_4.bin" && \
	-f "$binary_root/data_batch_5.bin" && -f "$binary_root/test_batch.bin" ]]; then
	printf 'CIFAR-10 TFDS binary files already exist under %s\n' "$binary_root"
	exit 0
fi

archive_path="$(mktemp "$data_root/cifar-10-binary.XXXXXX.tar.gz")"
trap 'rm -f "$archive_path"' EXIT
curl --fail --location --retry 3 "$archive_url" --output "$archive_path"
printf '%s  %s\n' "$archive_sha256" "$archive_path" | sha256sum --check
tar --extract --gzip --file "$archive_path" --directory "$data_root" --no-same-owner

for filename in data_batch_1.bin data_batch_2.bin data_batch_3.bin data_batch_4.bin data_batch_5.bin test_batch.bin; do
	if [[ ! -s "$binary_root/$filename" ]]; then
		printf 'Expected CIFAR-10 file missing after extraction: %s\n' "$binary_root/$filename" >&2
		exit 1
	fi
done

printf 'CIFAR-10 TFDS source archive verified and extracted to %s\n' "$binary_root"