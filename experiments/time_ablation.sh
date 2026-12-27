#!/usr/bin/env bash
# Timed ablation runs with in-run clock sampling.
#
#   time_ablation.sh <catalogue> <horizon_min> <reps> <settle_seconds>
#
# Samples clocks WHILE each run executes, not after it: a sample taken once the
# kernel has finished catches the card falling back to idle and cannot tell a
# throttled run from a finished one. Each run is preceded by a settle pause so a
# sustained sequence does not measure its own heat.
#
# Emits one CSV line per run to stdout. Counts are deterministic and are checked
# against the reference run; only wall time varies.
set -u

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
CAT="${1:?catalogue}"; H="${2:?horizon_min}"; REPS="${3:-5}"; SETTLE="${4:-20}"
OUT="$ROOT/experiments/results/ablations/pipeline_timed/logs"
mkdir -p "$OUT"

echo "variant,catalogue,horizon_min,rep,total_ms,k0_ms,k1_ms,k2_ms,k3_ms,routed,final_near,sm_clock_med,sm_clock_min,temp_max"

for rep in $(seq 1 "$REPS"); do
  for variant in base kmax4 decay; do
    case "$variant" in
      base)  BIN=verify_baseline.exe ;;
      kmax4) BIN=verify_kmax4.exe ;;
      decay) BIN=verify_ablate_decay.exe ;;
    esac
    sleep "$SETTLE"
    LOG="$OUT/timed_${variant}_${CAT}_${H}_r${rep}.log"
    CLK="$OUT/timed_${variant}_${CAT}_${H}_r${rep}.clk"
    : > "$CLK"
    ( while :; do
        nvidia-smi --query-gpu=clocks.sm,temperature.gpu --format=csv,noheader,nounits >> "$CLK"
        sleep 0.25
      done ) &
    SAMPLER=$!
    ( cd "$ROOT" && DELTA_ROUTE_KM=90 VERIFY_UNIQUE_COUNTS=1 \
        ./bin/"$BIN" "data/$CAT.bin" none "$H" 5.0 -1 0 0 > "$LOG" 2>&1 )
    kill "$SAMPLER" 2>/dev/null; wait "$SAMPLER" 2>/dev/null

    awk -v v="$variant" -v c="$CAT" -v h="$H" -v r="$rep" -v clk="$CLK" '
      /^ Catalog /   { gsub(/[(),]/," "); rtd=$7 }
      /^ K0 Descriptor/ { k0=$3 } /^ K1 Prune/ { k1=$4 }
      /^ K2 Emit/    { k2=$4 }   /^ K3 Confirm/ { k3=$4 }
      /^ Total Wall/ { tot=$4 }  /^ Final Distinct/ { fin=$4 }
      END {
        n=0; while ((getline line < clk) > 0) { split(line,a,", "); s[++n]=a[1]+0; if(a[2]+0>tmax) tmax=a[2]+0 }
        if (n>0) { for(i=1;i<n;i++) for(j=i+1;j<=n;j++) if(s[j]<s[i]){t=s[i];s[i]=s[j];s[j]=t}
                   med=s[int((n+1)/2)]; mn=s[1] } else { med=0; mn=0 }
        printf "%s,%s,%s,%s,%s,%s,%s,%s,%s,%d,%d,%d,%d,%d\n",
               v,c,h,r,tot,k0,k1,k2,k3,rtd,fin,med,mn,tmax
      }' "$LOG"
  done
done
