#!/usr/bin/env bash
# Connectivity check for the two separate sets of chambers, run from archcraft (jumpbox).
#   ALLIANCE: zone01-12 control pis (alliance-control-zoneN)  + alliance-zoneNN-camera01/02
#   MITACS:   zones 1,2,3,6,8,9: mitacs-zoneN control pi + mitacs-zoneNN-camera01/02
# Each host is checked only under its own name. Status: OK / UP, SSH FAILED / DOWN.
# Usage: check_zones.sh [alliance|mitacs]   (default: both)
DOM=ccis.ualberta.ca; TMO=5
MITACS_ZONES="1 2 3 6 8 9"; ALLIANCE_ZONES="$(seq 1 12)"
CTL_KEY=~/.ssh/controlpi_rsa; ALLIANCE_CAM_KEY=~/.ssh/plant_id_rsa

if [[ $(hostname -s) != archcraft ]]; then exec ssh -T archcraft 'bash -s -- '"$*" < "$0"; fi

probe() {  # label addr key
  local label=$1 addr=$2 key=$3 out
  if ! [[ $addr =~ ^[0-9.]+$ ]] && ! getent hosts "$addr" >/dev/null 2>&1; then
    printf '%-9s %-18s %-44s %s\n' "$GROUP" "$label" "$addr" "DOWN (DNS: no such name)"; return; fi
  if ! timeout "$TMO" bash -c "exec 3<>/dev/tcp/$addr/22" 2>/dev/null </dev/null; then
    printf '%-9s %-18s %-44s %s\n' "$GROUP" "$label" "$addr" "DOWN (port 22 unreachable)"; return; fi
  if out=$(ssh -n -T -o RequestTTY=no -o BatchMode=yes -o ConnectTimeout=$TMO -o StrictHostKeyChecking=accept-new \
        -o IdentitiesOnly=yes -i "$key" -l pi "$addr" true 2>&1); then st=OK
  else st="UP, SSH FAILED: $(tail -1 <<<"$out" | sed 's/^[^:]*: //')"; fi
  printf '%-9s %-18s %-44s %s\n' "$GROUP" "$label" "$addr" "$st"
}

tmp=$(mktemp -d); want=${1:-both}
if [[ $want != mitacs ]]; then
  for n in $ALLIANCE_ZONES; do z=$(printf '%02d' $n)
    GROUP=alliance probe zone$z alliance-control-zone$n.$DOM $CTL_KEY > $tmp/a$z &
    for c in 01 02; do GROUP=alliance probe zone$z-camera$c alliance-zone$z-camera$c.$DOM $ALLIANCE_CAM_KEY > $tmp/a$z-$c & done
  done
fi
if [[ $want != alliance ]]; then
  for n in $MITACS_ZONES; do z=$(printf '%02d' $n)
    GROUP=mitacs probe zone$z mitacs-zone$n.$DOM $CTL_KEY > $tmp/m$z &
    for c in 01 02; do GROUP=mitacs probe zone$z-camera$c mitacs-zone$z-camera$c.$DOM $CTL_KEY > $tmp/m$z-$c & done
  done
fi
wait
printf '%-9s %-18s %-44s %s\n' GROUP HOST ADDRESS STATUS
cat $tmp/* | sort -k1,1 -k2,2V | tee $tmp/all
for g in alliance mitacs; do t=$(grep -c "^$g " $tmp/all); [[ $t -gt 0 ]] && echo "$g: $(grep "^$g " $tmp/all | grep -c ' OK$') / $t OK"; done
rm -rf $tmp
