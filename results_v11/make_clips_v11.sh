#!/bin/bash
# v11 clips (17 Nov 2026): every vector method and the checklist planner on the same maps, engine build_v12 (corrected maps),
# camera on the player's base (Town Center or villagers when there is none yet), then the Wonder. 2-hour horizon at 240x.
# usage: make_clips_v11.sh POLICY "METHOD LABEL" MAPSPEC...   MAPSPEC: gen:7203 | bog_islands ...
cd "$(dirname "$0")/../.."
export AOE_LIVE_LIB="$PWD/aoe2_cpp/build_v12/libaoe2live.dylib"
unset AOE_NAMED_MAP_CACHE
P="$1"; L="$2"; shift 2
O=aoe2_cpp/results_v11/clips
for spec in "$@"; do
  if [[ "$spec" == gen:* ]]; then s=${spec#gen:}; mapargs="--seed $s"; tag="gen$s"; name="Generator seed $s"; cls="generator";
  else mapargs="--map $spec --seed 0"; tag="$spec"
       read name cls < <(python3 -c "
import sys
sys.path.insert(0,'.')
from aoe2_revised.named_maps import BY_KEY
lab,c=BY_KEY['$spec']
print(lab.replace(' ','_'), c)"); name=${name//_/ }; fi
  info=$(python3 -c "import json;print(json.dumps({'map':'''$name''','class':'''$cls''','method':'''$L'''}))")
  nice -n 15 env PYTHONPATH=. python3 -m aoe2_revised.export_video --cpp --cpp-policy "$P" $mapargs --players 1 \
     --seconds 7200 --speed 240 --fps 12 --size 1280x720 --follow wonder --zoom 0.4 --minimap 330 \
     --info "$info" --end-card 3 --stop-after-wonder 60 --out "$O/${L// /_}__${tag}.mp4" 2>&1 | grep -E "^wrote|Error|Traceback"
done
