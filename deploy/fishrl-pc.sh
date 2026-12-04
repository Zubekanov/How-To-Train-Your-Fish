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
#  the dashboard up until you press Enter, so the run can be read out. Closing
#  the terminal ends the session the same way, so start a run that is meant to
#  last inside tmux:   tmux new -s fish deploy/fishrl-pc.sh
#
#  A trainer that dies any other way (a crash, the OOM killer, its own exit
#  because the loop stalled) is resumed from $CKPT/latest.pt after 30 s. Three
#  deaths in a row that saved nothing new end the session instead: that is a
#  fault a restart does not clear. So do the trainer's own exits for too many
#  games raising in the workers and for --gpu without CUDA (after a driver
#  update: reboot).
#
#  The trainer's output is also appended to $CKPT/train.log, and each restart
#  to $CKPT/restarts.log.
#
#  Extra training flags pass through:   deploy/fishrl-pc.sh --max-hours 12
#  Environment: FISHRL_PY (default ~/.venv/bin/python),
#               FISHRL_CKPT (default <repo>/checkpoints-v4).
# ============================================================================
set -euo pipefail
# Until the trainer is up, Ctrl-C ends the script (the start-up commands below
# would otherwise absorb it).
trap 'exit 130' INT

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${FISHRL_PY:-$HOME/.venv/bin/python}"
CKPT="${FISHRL_CKPT:-$REPO/checkpoints-v4}"
cd "$REPO"

# The dashboard refuses a non-existent --ckpt-dir, and on a fresh run the
# trainer hasn't made it yet. A TEARDOWN left by a session that died before
# consuming it is not ours to honour.
mkdir -p "$CKPT"

# A second session on a directory that has one would take the first one's
# dashboard and eval panel down with it.
if "$PY" -c 'import sys
from fishrl.train.locks import is_locked
from fishrl.train.ownership import trainer_lock_path
sys.exit(0 if is_locked(trainer_lock_path(sys.argv[1])) else 1)' "$CKPT"; then
    echo "[fishrl-pc] a trainer is already running on $CKPT (trainer.lock is held); not starting a second session."
    exit 1
fi
rm -f "$CKPT/TEARDOWN"

# With the arguments that follow the directory, so that another lineage whose
# path begins with this one is not matched.
SERVE_PAT="fishrl.serve --ckpt-dir $CKPT --allow-actions"
EVAL_PAT="fishrl.eval.parallel_panel --ckpt-dir $CKPT --follow"
PANEL_PID=""
stop_panel() {
    # the panel runs in a session of its own, so its process group is the follow
    # loop, the panel in flight and that panel's workers
    [[ -n "$PANEL_PID" ]] && kill -- "-$PANEL_PID" 2>/dev/null || true
    pkill -f -- "$EVAL_PAT" 2>/dev/null || true
    PANEL_PID=""
}
cleanup() {
    stop_panel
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
    stop_panel
    setsid "$PY" -m fishrl.eval.parallel_panel --ckpt-dir "$CKPT" --follow 900 \
        --reserve-cores 12 --affinity 16,17,18,19,20,21,22,23,24,25,26,27 \
        --seat-diag-games 48 >>"$CKPT/eval-panel.log" 2>&1 &
    PANEL_PID=$!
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
# A closed terminal: the trainer checkpoints and exits on the hangup (it sets its
# own handler), and this script and the log's tee stay to see that through.
trap '' HUP
saved() { stat -c '%y %s' "$CKPT/latest.pt" 2>/dev/null || true; }
set +e
stalled=0
while :; do
    start_panel
    before="$(saved)"
    # tee -i: Ctrl-C is for the trainer; a tee that died of it would break the
    # trainer's next print
    PYTHONUNBUFFERED=1 "$PY" -m fishrl.train --resume --iters 0 --ckpt-dir "$CKPT" "${REGIME[@]}" \
        --report-every-seconds 900 --report-winrate-games 0 \
        --checkpoint-every-seconds 900 \
        --gpu --collect-workers 16 --reserve-cores 2 \
        --collect-affinity 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15 \
        --pipeline-collect --infer-server --compile "$@" 2>&1 | tee -ia "$CKPT/train.log"
    rc=${PIPESTATUS[0]}
    # 0: a requested stop or a reached cap. 2: bad arguments. 3: too many games
    # raised in the workers (a fault a restart would play into again). 4: --gpu
    # without CUDA. 130/143: interrupted or terminated before the graceful handler
    # was up. None of these is resumed.
    case "$rc" in 0|2|3|4|130|143) break ;; esac
    [[ -f "$CKPT/TEARDOWN" ]] && break
    # A trainer that resumes and fails before finishing an iteration writes
    # nothing; one that got anywhere saves that state on its way out.
    if [[ "$(saved)" == "$before" ]]; then
        stalled=$((stalled + 1))
    else
        stalled=0
    fi
    if (( stalled >= 3 )); then
        echo "[fishrl-pc] $(date '+%F %T') trainer died $stalled times in a row without saving anything new (last code $rc); not restarting." \
            | tee -a "$CKPT/restarts.log"
        break
    fi
    echo "[fishrl-pc] $(date '+%F %T') trainer died (code $rc); resuming from $CKPT/latest.pt in 30 s (Ctrl-C to end the session)" \
        | tee -a "$CKPT/restarts.log"
    sleep 30 || break
done

# The eval panel only checks trainer.lock between panels; an in-flight one
# would keep grinding after the session is over. Nothing it produces now is
# useful (the next session evaluates the final checkpoint anyway).
echo
echo "[fishrl-pc] trainer exited (code $rc); stopping the eval panel..."
stop_panel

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
