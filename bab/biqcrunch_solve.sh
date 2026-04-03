#!/bin/bash
set -euo pipefail

BAB_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$BAB_DIR/.." && pwd)"

INSTANCE_DIR="${INSTANCE_DIR:-}"
OUT_DIR="${OUT_DIR:-}"
NUM_INSTANCES="${NUM_INSTANCES:-0}"
BIQ_BIN="${BIQ_BIN:-$ROOT_DIR/BiqCrunch_second_release/BiqCrunch/problems/max-cut/biqcrunch}"
PARAM_FILE="${PARAM_FILE:-$ROOT_DIR/BiqCrunch_second_release/BiqCrunch/problems/max-cut/biq_crunch.param}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --instance-dir)
      INSTANCE_DIR="$2"
      shift 2
      ;;
    --out-dir)
      OUT_DIR="$2"
      shift 2
      ;;
    --num-instances)
      NUM_INSTANCES="$2"
      shift 2
      ;;
    --biq-bin)
      BIQ_BIN="$2"
      shift 2
      ;;
    --param-file)
      PARAM_FILE="$2"
      shift 2
      ;;
    *)
      echo "Unknown argument: $1" >&2
      exit 2
      ;;
  esac
done

if [[ -z "$INSTANCE_DIR" ]]; then
  INSTANCE_DIR="$ROOT_DIR/mac_all/rudy_quick"
fi
if [[ -z "$OUT_DIR" ]]; then
  OUT_DIR="$ROOT_DIR/bab_outputs/biqcrunch"
fi

if type module >/dev/null 2>&1; then
  module load openblas/0.3.27 >/dev/null 2>&1 || true
fi

if [[ ! -x "$BIQ_BIN" ]]; then
  (cd "$ROOT_DIR/BiqCrunch_second_release/BiqCrunch/src" && make LINALG=-lopenblas)
fi

mkdir -p "$OUT_DIR"

python - "$BAB_DIR" "$INSTANCE_DIR" "$OUT_DIR" "$BIQ_BIN" "$PARAM_FILE" "$NUM_INSTANCES" <<'PY'
import re
import subprocess
import sys
from pathlib import Path

bab_dir = Path(sys.argv[1])
instance_dir = Path(sys.argv[2])
out_dir = Path(sys.argv[3])
biq_bin = Path(sys.argv[4])
param_file = Path(sys.argv[5])
num_instances = int(sys.argv[6])

sys.path.insert(0, str(bab_dir))
from convert_biqmac_lib import mac_to_biqcrunch_bc

bc_dir = out_dir / "bc"
log_dir = out_dir / "logs"
bc_dir.mkdir(parents=True, exist_ok=True)
log_dir.mkdir(parents=True, exist_ok=True)

summary = out_dir / "summary.tsv"
summary.write_text("instance\tbiqcrunch_value\tstatus\n")

files = sorted(p for p in instance_dir.iterdir() if p.is_file())
if num_instances > 0:
    files = files[:num_instances]

for i, f in enumerate(files):
    bc_path = bc_dir / f"{f.name}.bc"
    bc_path.write_text(mac_to_biqcrunch_bc(f))

    proc = subprocess.run([str(biq_bin), str(bc_path), str(param_file)], capture_output=True, text=True, check=False)
    (log_dir / f"{f.name}.stdout.log").write_text(proc.stdout)
    (log_dir / f"{f.name}.stderr.log").write_text(proc.stderr)

    m = re.search(r"Maximum value\s*=\s*([+-]?\d+(?:\.\d+)?)", proc.stdout)
    value = float(m.group(1)) if m else float("nan")
    status = "OK" if proc.returncode == 0 else f"FAIL({proc.returncode})"
    with summary.open("a") as fp:
        fp.write(f"{f.name}\t{value:.6f}\t{status}\n")
    print(f"[{i + 1}/{len(files)}] {f.name}: biqcrunch={value:.6f} status={status}")

print(f"\nWrote: {summary}")
PY
