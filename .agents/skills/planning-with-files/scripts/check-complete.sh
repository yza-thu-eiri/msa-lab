#!/bin/bash
# Check whether all phases in a planning task are complete.
# Usage: ./check-complete.sh [path-to-task_plan.md]
# Env fallback: PLANNING_DIR
# Always exits 0; stdout reports state.

DEFAULT_PLAN="${PLANNING_DIR:-.}/task_plan.md"
PLAN_FILE="${1:-$DEFAULT_PLAN}"

if [ ! -f "$PLAN_FILE" ]; then
    echo "[planning-with-files] No task plan found at $PLAN_FILE — no active planning session there."
    exit 0
fi

TOTAL=$(grep -c "### Phase" "$PLAN_FILE" || true)
COMPLETE=$(grep -cF "**Status:** complete" "$PLAN_FILE" || true)
IN_PROGRESS=$(grep -cF "**Status:** in_progress" "$PLAN_FILE" || true)
PENDING=$(grep -cF "**Status:** pending" "$PLAN_FILE" || true)

if [ "$COMPLETE" -eq 0 ] && [ "$IN_PROGRESS" -eq 0 ] && [ "$PENDING" -eq 0 ]; then
    COMPLETE=$(grep -c "\[complete\]" "$PLAN_FILE" || true)
    IN_PROGRESS=$(grep -c "\[in_progress\]" "$PLAN_FILE" || true)
    PENDING=$(grep -c "\[pending\]" "$PLAN_FILE" || true)
fi

: "${TOTAL:=0}"
: "${COMPLETE:=0}"
: "${IN_PROGRESS:=0}"
: "${PENDING:=0}"

if [ "$COMPLETE" -eq "$TOTAL" ] && [ "$TOTAL" -gt 0 ]; then
    echo "[planning-with-files] ALL PHASES COMPLETE ($COMPLETE/$TOTAL) — $PLAN_FILE"
else
    echo "[planning-with-files] Task in progress ($COMPLETE/$TOTAL phases complete) — $PLAN_FILE"
    if [ "$IN_PROGRESS" -gt 0 ]; then
        echo "[planning-with-files] $IN_PROGRESS phase(s) still in progress."
    fi
    if [ "$PENDING" -gt 0 ]; then
        echo "[planning-with-files] $PENDING phase(s) pending."
    fi
fi

exit 0
