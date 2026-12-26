#!/bin/bash
set -eu
folder="$(cd "$(dirname "$0")" && pwd)"
if [[ -z "${CARLA_PC_IP:-}" ]]; then
  read -r -p "Windows CARLA IP address: " CARLA_PC_IP
fi
if [[ -z "${CARLA_MAC_IP:-}" ]]; then
  read -r -p "Mac simulator IP address: " CARLA_MAC_IP
fi
exec "$folder/Start CARLA.command" --paired-pc "$CARLA_PC_IP" --bind "$CARLA_MAC_IP" "$@"
