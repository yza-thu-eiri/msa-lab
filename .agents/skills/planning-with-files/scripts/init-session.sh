#!/bin/bash
# Initialize planning files for a new complex task.
# Usage: ./init-session.sh [project-name] [planning-dir]
# Env fallback: PLANNING_DIR

set -e

PROJECT_NAME="${1:-project}"
PLANNING_DIR="${2:-${PLANNING_DIR:-.}}"
DATE=$(date +%Y-%m-%d)

mkdir -p "$PLANNING_DIR"

PLAN_FILE="$PLANNING_DIR/task_plan.md"
FINDINGS_FILE="$PLANNING_DIR/findings.md"
PROGRESS_FILE="$PLANNING_DIR/progress.md"

echo "Initializing planning files for: $PROJECT_NAME"
echo "Planning workspace: $PLANNING_DIR"

if [ ! -f "$PLAN_FILE" ]; then
    cat > "$PLAN_FILE" << EOF
# Task Plan: $PROJECT_NAME

## Goal
[One sentence describing the end state]

## Current Phase
Phase 1

## Phases

### Phase 1: Requirements & Discovery
- [ ] Understand user intent
- [ ] Identify constraints
- [ ] Document durable findings
- **Status:** in_progress

### Phase 2: Planning & Structure
- [ ] Define approach
- [ ] Confirm interfaces / ownership
- **Status:** pending

### Phase 3: Implementation
- [ ] Execute the plan
- **Status:** pending

### Phase 4: Testing & Verification
- [ ] Verify requirements met
- [ ] Record observed evidence
- **Status:** pending

### Phase 5: Delivery / Closeout
- [ ] Review outputs
- [ ] Freeze or hand off the workspace
- **Status:** pending

## Decisions Made
| Decision | Rationale |
|----------|-----------|

## Errors Encountered
| Error | Resolution |
|-------|------------|
EOF
    echo "Created $PLAN_FILE"
else
    echo "$PLAN_FILE already exists, skipping"
fi

if [ ! -f "$FINDINGS_FILE" ]; then
    cat > "$FINDINGS_FILE" << 'EOF'
# Findings & Decisions

## Requirements
-

## Research / Design Findings
-

## Technical Decisions
| Decision | Rationale |
|----------|-----------|

## Issues Encountered
| Issue | Resolution |
|-------|------------|

## Resources
-
EOF
    echo "Created $FINDINGS_FILE"
else
    echo "$FINDINGS_FILE already exists, skipping"
fi

if [ ! -f "$PROGRESS_FILE" ]; then
    cat > "$PROGRESS_FILE" << EOF
# Progress Log

## Session: $DATE

### Current Status
- **Phase:** 1 - Requirements & Discovery
- **Started:** $DATE

### Actions Taken
-

### Test / Evidence Results
| Check | Expected | Actual | Status |
|-------|----------|--------|--------|

### Errors
| Error | Resolution |
|-------|------------|
EOF
    echo "Created $PROGRESS_FILE"
else
    echo "$PROGRESS_FILE already exists, skipping"
fi

echo ""
echo "Planning files initialized in $PLANNING_DIR"
echo "Files: task_plan.md, findings.md, progress.md"
