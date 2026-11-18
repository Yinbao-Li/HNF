#!/usr/bin/env bash
# Shim → hdd/scripts/hdd_pilot_compare.sh
exec "$(cd "$(dirname "$0")/.." && pwd)/hdd/scripts/hdd_pilot_compare.sh" "$@"
