#!/usr/bin/env bash

set -euo pipefail
script_dir=$(dirname "$(realpath "$0")")
exec "${script_dir}/_run_fit.sh" recurrence least_squares "$@"
