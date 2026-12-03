#!/usr/bin/env bash
# Join a Wi-Fi network on the Pupper, while it runs or not (moves nothing). From the Pupper's own terminal, or over
# SSH or Tailscale from a laptop:
#
#   robot/wifi.sh                      # the networks in range, and the one it is on
#   robot/wifi.sh "Andrew"             # a network it has joined before (saved), or an open one
#   robot/wifi.sh "My Hotspot" PASS    # a new one, with its password (saved for next time)
#
# If joining fails it goes back to the network it was on, so an SSH session isn't stranded. Over SSH the session
# drops while it switches: reconnect at the new address (Tailscale's stays the same).
set -u
now=$(nmcli -t -f NAME,DEVICE connection show --active | grep ":wlan0$" | cut -d: -f1)
if [ $# -eq 0 ]; then
  echo "on: ${now:-nothing}  ($(hostname -I | cut -d' ' -f1))"
  sudo -n nmcli dev wifi rescan 2>/dev/null; sleep 2
  nmcli -f SSID,SIGNAL,SECURITY dev wifi list | sort -u -k1,1 | sort -k2 -nr | head -20
  echo "saved: $(nmcli -t -f NAME,TYPE connection show | grep ':802-11-wireless$' | cut -d: -f1 | paste -sd, -)"
  exit 0
fi
ssid=$1; pass=${2:-}
log=/tmp/wifi_switch.log
# In the background, so it finishes even when switching drops this SSH session. The name and password go in as
# environment variables, so any characters in them are safe.
WIFI_SSID=$ssid WIFI_PASS=$pass WIFI_WAS=$now WIFI_LOG=$log nohup sh -c '
  sleep 1
  if [ -z "$WIFI_PASS" ] && nmcli -t -f NAME connection show | grep -qxF "$WIFI_SSID"; then
    sudo -n nmcli connection up "$WIFI_SSID"
  elif [ -n "$WIFI_PASS" ]; then
    sudo -n nmcli dev wifi connect "$WIFI_SSID" password "$WIFI_PASS"
  else
    sudo -n nmcli dev wifi connect "$WIFI_SSID"
  fi > "$WIFI_LOG" 2>&1 || {
    echo "failed: going back to ${WIFI_WAS:-the old network}" >> "$WIFI_LOG"
    [ -n "$WIFI_WAS" ] && sudo -n nmcli connection up "$WIFI_WAS" >> "$WIFI_LOG" 2>&1
  }
' > /dev/null 2>&1 &
echo "joining \"$ssid\" (was on ${now:-nothing}); the result goes to $log"
