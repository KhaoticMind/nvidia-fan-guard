#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if [[ "${EUID}" -ne 0 ]]; then
  echo "Please run as root (e.g. sudo ./install.sh)" >&2
  exit 1
fi

install -m 0755 "${SCRIPT_DIR}/nvidia-fan-guard.py" /usr/local/sbin/nvidia-fan-guard.py

if [[ ! -f /etc/nvidia-fan-guard.conf ]]; then
  install -m 0644 "${SCRIPT_DIR}/nvidia-fan-guard.conf" /etc/nvidia-fan-guard.conf
  echo "Installed default config to /etc/nvidia-fan-guard.conf"
else
  echo "Keeping existing /etc/nvidia-fan-guard.conf (compare with nvidia-fan-guard.conf if updating)"
fi

install -m 0644 "${SCRIPT_DIR}/nvidia-fan-guard.service" /etc/systemd/system/nvidia-fan-guard.service

systemctl daemon-reload
systemctl enable --now nvidia-fan-guard.service
systemctl status nvidia-fan-guard.service --no-pager
