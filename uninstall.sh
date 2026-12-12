#!/usr/bin/env bash
set -euo pipefail

if [[ "${EUID}" -ne 0 ]]; then
  echo "Please run as root (e.g. sudo ./uninstall.sh)" >&2
  exit 1
fi

if systemctl list-unit-files | grep -q '^nvidia-fan-guard\.service'; then
  systemctl disable --now nvidia-fan-guard.service || true
fi

rm -f /etc/systemd/system/nvidia-fan-guard.service
rm -f /usr/local/sbin/nvidia-fan-guard.py
systemctl daemon-reload

echo "Removed nvidia-fan-guard service and binary (GPU fans restored to automatic control)."
echo "Note: /etc/nvidia-fan-guard.conf was preserved; delete it manually if no longer needed."
