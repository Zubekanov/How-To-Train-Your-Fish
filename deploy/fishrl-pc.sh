#!/usr/bin/env bash
# ============================================================================
#  One-command training session for fishrl on the Linux training PC
#  (i7-14700KF 8P+12E / 28 LPs, RTX 3060). Linux counterpart of fishrl-pc.bat:
#
#    1. starts the LAN dashboard in the background and opens it in the
#       default browser (http://<lan-ip>:8765/)
#    2. runs win-rate panels on the E-cores alongside the session, every 15 min
#    3. trains in THIS terminal: resumes $CKPT/latest.pt, or fresh-starts (with
#       the architecture in deploy/train-v4.args) when the dir is empty
#
#  End with Ctrl-C or the dashboard's "End training session": either way the
#  trainer checkpoints gracefully at the next iteration boundary. The button
#  also closes the session (eval panel, dashboard, this script); Ctrl-C keeps
#  the dashboard up until you press Enter, so the run can be read out.
#
#  A trainer that dies any other way (a crash, the OOM killer) is resumed from
#  $CKPT/latest.pt after 30 s. Three deaths in a row within 5 minutes of their
#  start end the session instead: that is a fault a restart does not clear. So
#  does the trainer's own exit for too many games raising in the workers.
#
#  Extra training flags pass through:   deploy/fishrl-pc.sh --max-hours 12
#  Environment: FISHRL_PY (default ~/.venv/bin/python),
#               FISHRL_CKPT (default <repo>/checkpoints-v4).
# ============================================================================
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${FISHRL_PY:-$HOME/.venv/bin/python}"
CKPT="${FISHRL_CKPT:-$REPO/checkpoints-v4}"
cd "$REPO"

# The dashboard refuses a non-existent --ckpt-dir, and on a fresh run the
# trainer hasn't made it yet. A TEARDOWN left by a session that died before
# consuming it is not ours to honour.
mkdir -p "$CKPT"
rm -f "$CKPT/TEARDOWN"

SERVE_PAT="fishrl.serve --ckpt-dir $CKPT"
EVAL_PAT="fishrl.eval.parallel_panel --ckpt-dir $CKPT"
cleanup() {
    pkill -f -- "$EVAL_PAT" 2>/dev/null || true
    pkill -f -- "$SERVE_PAT" 2>/dev/null || true
}
trap cleanup EXIT

# Background jobs of a non-interactive script ignore SIGINT, so Ctrl-C reaches
# only the trainer. Logs sit next to the lineage.
pkill -f -- "$SERVE_PAT" 2>/dev/null || true          # stale instance on the port
"$PY" -m fishrl.serve --ckpt-dir "$CKPT" --allow-actions --actions-mode session \
    >"$CKPT/serve.log" 2>&1 &
# Win-rate panels: waits for the trainer (trainer.lock), evals every 15 min on
# the E-cores (LPs 16-27), exits when the trainer does. Started afresh with each
# trainer start: one that outlived a dead trainer may be on its way out.
: >"$CKPT/eval-panel.log"
start_panel() {
    pkill -f -- "$EVAL_PAT" 2>/dev/null || true
    "$PY" -m fishrl.eval.parallel_panel --ckpt-dir "$CKPT" --follow 900 \
        --reserve-cores 12 --affinity 16,17,18,19,20,21,22,23,24,25,26,27 \
        --seat-diag-games 48 >>"$CKPT/eval-panel.log" 2>&1 &
}

# Open the address the dashboard actually binds (lan_ip(), the helper
# fishrl.serve binds with), not the hostname.
LANIP="$("$PY" -c 'from fishrl.serve.__main__ import lan_ip; print(lan_ip())' 2>/dev/null || true)"
LANIP="${LANIP:-127.0.0.1}"
echo "[fishrl-pc] dashboard: http://$LANIP:8765/  (log: $CKPT/serve.log)"
if command -v xdg-open >/dev/null && [[ -n "${DISPLAY:-}${WAYLAND_DISPLAY:-}" ]]; then
    (sleep 3; xdg-open "http://$LANIP:8765/" >/dev/null 2>&1) &
fi

# Training-regime flags come from deploy/train-v4.args (one line): the v4 fresh-run
# regime (deploy/train.args is v3's end-of-run regime, kept with that record).
# Machine flags:
# 16 collect workers on both hyperthreads of every P-core (LPs 0-15), uniform
# so the per-iteration straggler barrier never waits on an E-core; the eval
# panel keeps the E-cores; trainer/infer-server threads float. --compile needs
# Triton, which Linux PyTorch wheels bundle (1348 vs 1082 it/h, DESIGN 6.6).
read -r -a REGIME <"$REPO/deploy/train-v4.args"
trap ':' INT                       # the script outlives Ctrl-C; the trainer gets the default
set +e
early_deaths=0
while :; do
    start_panel
    started=$SECONDS
    "$PY" -m fishrl.train --resume --iters 0 --ckpt-dir "$CKPT" "${REGIME[@]}" \
        --report-every-seconds 900 --report-winrate-games 0 \
        --checkpoint-every-seconds 900 \
        --gpu --collect-workers 16 --reserve-cores 2 \
        --collect-affinity 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15 \
        --pipeline-collect --infer-server --compile "$@"
    rc=$?
    # 0: a requested stop or a reached cap. 2: bad arguments. 3: too many games
    # raised in the workers (a fault a restart would play into again). 130/143:
    # interrupted or terminated before the graceful handler was up. None of these
    # is resumed.
    case "$rc" in 0|2|3|130|143) break ;; esac
    [[ -f "$CKPT/TEARDOWN" ]] && break
    if (( SECONDS - started < 300 )); then
        early_deaths=$((early_deaths + 1))
    else
        early_deaths=0
    fi
    if (( early_deaths >= 3 )); then
        echo "[fishrl-pc] trainer died $early_deaths times in a row soon after starting (last code $rc); not restarting."
        break
    fi
    echo "[fishrl-pc] $(date '+%F %T') trainer died (code $rc); resuming from $CKPT/latest.pt in 30 s (Ctrl-C to end the session)" \
        | tee -a "$CKPT/restarts.log"
    sleep 30 || break
done
set -e

# The eval panel only checks trainer.lock between panels; an in-flight one
# would keep grinding after the session is over. Nothing it produces now is
# useful (the next session evaluates the final checkpoint anyway).
echo
echo "[fishrl-pc] trainer exited (code $rc); stopping the eval panel..."
pkill -f -- "$EVAL_PAT" 2>/dev/null || true

if (( rc == 0 )); then
    ended="Session ended; the trainer checkpointed to $CKPT/latest.pt."
else
    ended="Session ended: the trainer exited with code $rc; the newest save is $CKPT/latest.pt."
fi
if [[ -f "$CKPT/TEARDOWN" ]]; then
    rm -f "$CKPT/TEARDOWN"
    echo "[fishrl-pc] full teardown requested from the dashboard; closing it too."
    echo "[fishrl-pc] $ended"
    exit "$rc"
fi

echo "$ended"
echo "The dashboard is still running at http://$LANIP:8765/"
read -r -p "Press Enter to stop it... " _ || true
exit "$rc"
