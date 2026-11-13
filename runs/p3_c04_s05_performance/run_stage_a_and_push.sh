#!/usr/bin/env bash
set -euo pipefail

CASE_NAME="${1:-}"
if [[ -z "${CASE_NAME}" ]]; then
  echo "usage: $0 <n1024_preflight|n4096_stage_a>" >&2
  exit 2
fi

REPO_ROOT="$(git rev-parse --show-toplevel)"
cd "${REPO_ROOT}"

BRANCH="$(git branch --show-current)"
if [[ "${BRANCH}" != "learn/phase3" ]]; then
  echo "ERROR: expected branch learn/phase3, got ${BRANCH:-<detached>}" >&2
  exit 2
fi

RUNS_ROOT="runs/p3_c04_s05_performance"
BEFORE_LIST="$(mktemp)"
AFTER_LIST="$(mktemp)"
cleanup() {
  rm -f -- "${BEFORE_LIST}" "${AFTER_LIST}"
}
trap cleanup EXIT

find "${RUNS_ROOT}" -maxdepth 1 -type d -name "stage_a_*_${CASE_NAME}_*" -print \
  | sort >"${BEFORE_LIST}"

set +e
bash "${RUNS_ROOT}/run_stage_a.sh" "${CASE_NAME}"
RUN_EXIT=$?
set -e

find "${RUNS_ROOT}" -maxdepth 1 -type d -name "stage_a_*_${CASE_NAME}_*" -print \
  | sort >"${AFTER_LIST}"
mapfile -t NEW_RUNS < <(comm -13 "${BEFORE_LIST}" "${AFTER_LIST}")
if [[ "${#NEW_RUNS[@]}" -ne 1 ]]; then
  echo "ERROR: expected exactly one new run directory, found ${#NEW_RUNS[@]}" >&2
  printf '%s\n' "${NEW_RUNS[@]}" >&2
  exit 1
fi
RUN_DIR="${NEW_RUNS[0]}"

for required in command.txt environment_before.txt environment_after.txt \
  exit_code.txt source_sha256.txt stdout_stderr.log; do
  if [[ ! -f "${RUN_DIR}/${required}" ]]; then
    echo "ERROR: missing evidence file ${RUN_DIR}/${required}" >&2
    exit 1
  fi
done

if rg -n -i \
  '(api[_-]?key|access[_-]?token|secret[_-]?key|authorization:|password=|BEGIN (RSA|OPENSSH|EC) PRIVATE KEY)' \
  "${RUN_DIR}"; then
  echo "ERROR: possible credential found; refusing to commit ${RUN_DIR}" >&2
  exit 1
fi

git pull --ff-only origin "${BRANCH}"
read -r LOCAL_AHEAD REMOTE_AHEAD < <(
  git rev-list --left-right --count "HEAD...origin/${BRANCH}"
)
if [[ "${LOCAL_AHEAD}" -ne 0 || "${REMOTE_AHEAD}" -ne 0 ]]; then
  echo "ERROR: branch is not synchronized after pull: local_ahead=${LOCAL_AHEAD}, remote_ahead=${REMOTE_AHEAD}" >&2
  exit 1
fi
git add -- "${RUN_DIR}"

RUN_STATUS="pass"
if [[ "${RUN_EXIT}" -ne 0 ]]; then
  RUN_STATUS="fail-exit-${RUN_EXIT}"
fi
git commit --only -m \
  "test(p3-c04): archive ${CASE_NAME} ${RUN_STATUS} $(basename "${RUN_DIR}")" \
  -- "${RUN_DIR}"
git push origin "${BRANCH}"
git fetch origin "${BRANCH}"

LOCAL_SHA="$(git rev-parse HEAD)"
REMOTE_SHA="$(git rev-parse "origin/${BRANCH}")"
if [[ "${LOCAL_SHA}" != "${REMOTE_SHA}" ]]; then
  echo "ERROR: push verification failed: local=${LOCAL_SHA} remote=${REMOTE_SHA}" >&2
  exit 1
fi

echo "ARCHIVED_RUN=${RUN_DIR}"
echo "ARCHIVE_COMMIT=${LOCAL_SHA}"
exit "${RUN_EXIT}"
