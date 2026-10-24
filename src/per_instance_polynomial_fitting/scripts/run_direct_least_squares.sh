#!/usr/bin/env bash

set -euo pipefail
script_dir=$(dirname "$(realpath "$0")")
exec "${script_dir}/_run_fit.sh" direct least_squares "$@"
