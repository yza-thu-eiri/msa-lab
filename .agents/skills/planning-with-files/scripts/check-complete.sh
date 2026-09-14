#!/bin/bash
# Check whether all phases in a planning task are complete.
# Usage: ./check-complete.sh [path-to-task_plan.md]
# Resolution when path is omitted:
#   PLANNING_DIR env -> CURRENT_STATE.md active_planning -> project root
# Always exits 0; stdout reports state.

PROJECT_ROOT="$(git rev-parse --show-toplevel 2>/dev/null || pwd)"
STATE_FILE="$PROJECT_ROOT/docs/course_context/CURRENT_STATE.md"
EXPLICIT_PLAN="${1:-}"

resolve_relative_to_project_root() {
    case "$1" in
        /*) printf '%s\n' "$1" ;;
        *)  printf '%s/%s\n' "$PROJECT_ROOT" "$1" ;;
    esac
}

if [ -n "$EXPLICIT_PLAN" ]; then
    PLAN_FILE="$(resolve_relative_to_project_root "$EXPLICIT_PLAN")"
elif [ -n "${PLANNING_DIR:-}" ]; then
    PLAN_FILE="$(resolve_relative_to_project_root "$PLANNING_DIR")/task_plan.md"
elif [ -f "$STATE_FILE" ]; then
    DECLARED_PLANNING="$(sed -n 's/^active_planning:[[:space:]]*//p' "$STATE_FILE" | head -n 1 | tr -d '\r')"
    if [ -n "$DECLARED_PLANNING" ]; then
        PLAN_FILE="$(resolve_relative_to_project_root "$DECLARED_PLANNING")/task_plan.md"
    else
        PLAN_FILE="$PROJECT_ROOT/task_plan.md"
    fi
else
    PLAN_FILE="$PROJECT_ROOT/task_plan.md"
fi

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
