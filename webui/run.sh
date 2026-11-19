#!/usr/bin/env bash
set -euo pipefail

# Inherit the deployment environment. app.py owns the shared defaults.
cd "$(dirname "$0")/.."
exec python webui/app.py
