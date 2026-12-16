#!/bin/bash
set -e
DIR="$(cd "$(dirname "$0")" && pwd)"
exec "$DIR/python/run_gui.command" "$@"
