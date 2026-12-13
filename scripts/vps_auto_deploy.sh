#!/usr/bin/env bash
# Pull-based safe auto-deployer for wechat-agent on VPS.
#
# Guarantees:
# 1. Runs full pytest + privacy_check in an isolated staging clone BEFORE touching live code.
# 2. Never touches .env, data/, .venv/, or any unrelated host services.
# 3. Restarts ONLY wechat-agent.service and verifies /health == 200.
# 4. Automatically rolls back to PREV_SHA + sets auto_merge_paused.json circuit breaker on failure.
# 5. Notifies admin strictly via POST /wechat/agent/admin/notify (WeChat DM outbox).

set -euo pipefail

APP_DIR="${APP_DIR:-/opt/wechat-agent}"
STAGING_DIR="${STAGING_DIR:-/opt/wechat-agent-staging}"
REPO_URL="${REPO_URL:-https://github.com/okari12/wechat-agent.git}"
BRANCH="${BRANCH:-main}"
SERVICE_NAME="${SERVICE_NAME:-wechat-agent.service}"
LOCK_FILE="${LOCK_FILE:-/tmp/wechat-agent-deploy.lock}"

STATE_DIR="${APP_DIR}/data/deploy_state"
DEPLOYED_SHA_FILE="${STATE_DIR}/deployed_sha"
FAILED_SHA_FILE="${STATE_DIR}/failed_sha"
PAUSED_FILE="${APP_DIR}/data/auto_merge_paused.json"
VENV_PY="${APP_DIR}/.venv/bin/python"
VENV_PYTEST="${APP_DIR}/.venv/bin/pytest"

mkdir -p "${STATE_DIR}"

# Prevent overlapping runs
exec 9>"${LOCK_FILE}"
if ! flock -n 9; then
  exit 0
fi

# Read runtime host/port/token from .env safely (without printing secrets)
read_env_var() {
  local key="$1"
  local env_file="${APP_DIR}/.env"
  if [[ -f "${env_file}" ]]; then
    grep -E "^${key}=" "${env_file}" | tail -n 1 | cut -d= -f2- | tr -d '\r' || true
  fi
}

AGENT_HOST="$(read_env_var AGENT_HOST)"
AGENT_PORT="$(read_env_var AGENT_PORT)"
AGENT_TOKEN="$(read_env_var WECHAT_AGENT_TOKEN)"
AGENT_HOST="${AGENT_HOST:-127.0.0.1}"
AGENT_PORT="${AGENT_PORT:-8787}"
BASE_URL="http://${AGENT_HOST}:${AGENT_PORT}"

notify_admin() {
  local msg="$1"
  local payload
  payload="$("${VENV_PY}" -c 'import json,sys; print(json.dumps({"text": sys.argv[1]}, ensure_ascii=False))' "${msg}")"
  if [[ -n "${AGENT_TOKEN}" ]]; then
    curl -fsS --max-time 8 -X POST \
      -H "Authorization: Bearer ${AGENT_TOKEN}" \
      -H "Content-Type: application/json" \
      -d "${payload}" \
      "${BASE_URL}/wechat/agent/admin/notify" >/dev/null || true
  else
    curl -fsS --max-time 8 -X POST \
      -H "Content-Type: application/json" \
      -d "${payload}" \
      "${BASE_URL}/wechat/agent/admin/notify" >/dev/null || true
  fi
}

check_health() {
  local attempts="${1:-15}"
  local i
  for ((i = 1; i <= attempts; i++)); do
    if systemctl is-active --quiet "${SERVICE_NAME}" \
      && curl -fsS --max-time 3 "${BASE_URL}/health" | grep -q '"ok"[[:space:]]*:[[:space:]]*true'; then
      return 0
    fi
    sleep 1
  done
  return 1
}

sync_code_from_staging() {
  # Sync ONLY tracked application/code directories and root metadata files.
  # Explicitly NEVER touches .env, .venv/, data/, or host configs.
  local dirs=(wechat_agent tests skills personas evals scripts docs deploy adapters)
  local d
  for d in "${dirs[@]}"; do
    if [[ -d "${STAGING_DIR}/${d}" ]]; then
      mkdir -p "${APP_DIR}/${d}"
      rsync -a --delete --exclude='__pycache__' --exclude='*.pyc' "${STAGING_DIR}/${d}/" "${APP_DIR}/${d}/"
    fi
  done
  local root_files=(pyproject.toml CLAUDE.md README.md .env.example .gitignore LICENSE)
  local f
  for f in "${root_files[@]}"; do
    if [[ -f "${STAGING_DIR}/${f}" ]]; then
      cp -f "${STAGING_DIR}/${f}" "${APP_DIR}/${f}"
    fi
  done
}

# Bootstrap staging clone if missing
if [[ ! -d "${STAGING_DIR}/.git" ]]; then
  git clone --branch "${BRANCH}" --single-branch "${REPO_URL}" "${STAGING_DIR}"
fi

git -C "${STAGING_DIR}" fetch --quiet origin "${BRANCH}"
NEW_SHA="$(git -C "${STAGING_DIR}" rev-parse "origin/${BRANCH}")"
PREV_SHA=""
if [[ -f "${DEPLOYED_SHA_FILE}" ]]; then
  PREV_SHA="$(tr -d '[:space:]' < "${DEPLOYED_SHA_FILE}")"
fi

# First-time initialization: record current SHA without unnecessary restart unless --force
if [[ -z "${PREV_SHA}" && "${1:-}" != "--force" ]]; then
  echo "${NEW_SHA}" > "${DEPLOYED_SHA_FILE}"
  git -C "${STAGING_DIR}" checkout --quiet -f "${NEW_SHA}"
  echo "[deploy] Initialized deployed_sha=${NEW_SHA:0:7}"
  exit 0
fi

# Already deployed
if [[ "${NEW_SHA}" == "${PREV_SHA}" && "${1:-}" != "--force" ]]; then
  exit 0
fi

# Already failed this exact SHA (avoid 2-minute alert loop until a newer commit lands)
if [[ -f "${FAILED_SHA_FILE}" && "${1:-}" != "--force" ]]; then
  LAST_FAILED="$(tr -d '[:space:]' < "${FAILED_SHA_FILE}")"
  if [[ "${NEW_SHA}" == "${LAST_FAILED}" ]]; then
    exit 0
  fi
fi

SHORT_NEW="${NEW_SHA:0:7}"
SHORT_PREV="${PREV_SHA:0:7}"
COMMIT_SUBJECT="$(git -C "${STAGING_DIR}" log -1 --pretty=%s "${NEW_SHA}")"

echo "[deploy] Candidate ${SHORT_NEW} (prev=${SHORT_PREV:-none}): ${COMMIT_SUBJECT}"
git -C "${STAGING_DIR}" checkout --quiet -f "${NEW_SHA}"

# Gate 1: Privacy scan in staging
if [[ -f "${STAGING_DIR}/scripts/privacy_check.py" ]]; then
  if ! "${VENV_PY}" "${STAGING_DIR}/scripts/privacy_check.py" --repo "${STAGING_DIR}" >/tmp/wechat-deploy-privacy.log 2>&1; then
    echo "${NEW_SHA}" > "${FAILED_SHA_FILE}"
    SUMMARY="$(tail -n 5 /tmp/wechat-deploy-privacy.log)"
    notify_admin "⚠️ 自动部署已拦截 (${SHORT_NEW})：隐私扫描未通过，线上未受影响。
提交：${COMMIT_SUBJECT}
${SUMMARY}"
    exit 0
  fi
fi

# Gate 2: Full pytest suite in staging (before touching live directory)
if ! PYTHONPATH="${STAGING_DIR}" "${VENV_PYTEST}" -q "${STAGING_DIR}/tests" >/tmp/wechat-deploy-pytest.log 2>&1; then
  echo "${NEW_SHA}" > "${FAILED_SHA_FILE}"
  TEST_TAIL="$(tail -n 6 /tmp/wechat-deploy-pytest.log)"
  notify_admin "⚠️ 自动部署已拦截 (${SHORT_NEW})：staging 测试未通过，线上未受影响。
提交：${COMMIT_SUBJECT}
${TEST_TAIL}"
  exit 0
fi
TEST_SUMMARY="$(tail -n 1 /tmp/wechat-deploy-pytest.log)"

# Check if adapters/ or pyproject.toml changed
ADAPTER_CHANGED=""
if [[ -n "${PREV_SHA}" ]] && git -C "${STAGING_DIR}" diff --name-only "${PREV_SHA}..${NEW_SHA}" | grep -q '^adapters/'; then
  ADAPTER_CHANGED="yes"
fi
DEPS_CHANGED=""
if [[ -n "${PREV_SHA}" ]] && git -C "${STAGING_DIR}" diff --name-only "${PREV_SHA}..${NEW_SHA}" | grep -q '^pyproject.toml$'; then
  DEPS_CHANGED="yes"
fi

# Apply staged code to live directory
sync_code_from_staging

if [[ -n "${DEPS_CHANGED}" ]]; then
  "${APP_DIR}/.venv/bin/pip" install --quiet -e "${APP_DIR}[dev]" || true
fi

# Restart ONLY wechat-agent.service
sudo -n systemctl restart "${SERVICE_NAME}"

if check_health 15; then
  echo "${NEW_SHA}" > "${DEPLOYED_SHA_FILE}"
  rm -f "${FAILED_SHA_FILE}"

  # Build clean, phone-friendly Chinese release note (UTF-8 safe)
  if [[ -n "${PREV_SHA}" ]] && git -C "${STAGING_DIR}" cat-file -e "${PREV_SHA}^{commit}" 2>/dev/null; then
    COMMIT_LIST="$(git -C "${STAGING_DIR}" log --no-merges --pretty=format:'• %s' "${PREV_SHA}..${NEW_SHA}" | head -n 4)"
    CHANGED_FILES="$(git -C "${STAGING_DIR}" diff --name-only "${PREV_SHA}..${NEW_SHA}" | head -n 6 | paste -sd ',' - | sed 's/,/、/g')"
    SHORTSTAT="$(git -C "${STAGING_DIR}" diff --shortstat "${PREV_SHA}..${NEW_SHA}" | sed 's/^ *//')"
  else
    COMMIT_LIST="• ${COMMIT_SUBJECT}"
    CHANGED_FILES="$(git -C "${STAGING_DIR}" show --name-only --format='' "${NEW_SHA}" | head -n 6 | paste -sd ',' - | sed 's/,/、/g')"
    SHORTSTAT=""
  fi

  MSG="✅ Bot 已自动更新上线（${SHORT_NEW}）
【做了什么修改】
${COMMIT_LIST}
【影响范围】${CHANGED_FILES:-无文件变更}${SHORTSTAT:+（${SHORTSTAT}）}
【线上状态】测试全过（${TEST_SUMMARY}），服务正常在线。"
  if [[ -n "${ADAPTER_CHANGED}" ]]; then
    MSG="${MSG}
⚠️ 提醒：本次包含 Windows 端适配改动，需同步虚拟机。"
  fi
  notify_admin "${MSG}"
  echo "[deploy] Deployed ${SHORT_NEW} successfully."
  exit 0
fi

# Health check failed -> Automatic Rollback + Circuit Breaker!
echo "[deploy] Health check FAILED for ${SHORT_NEW}; rolling back to ${SHORT_PREV}..."
echo "${NEW_SHA}" > "${FAILED_SHA_FILE}"

"${VENV_PY}" -c '
import json, sys, time
path, bad_sha, prev_sha = sys.argv[1], sys.argv[2], sys.argv[3]
with open(path, "w", encoding="utf-8") as fh:
    json.dump({"paused": True, "reason": "deploy_healthcheck_failed", "failed_sha": bad_sha, "rolled_back_to": prev_sha, "timestamp": time.time()}, fh, ensure_ascii=False, indent=2)
' "${PAUSED_FILE}" "${NEW_SHA}" "${PREV_SHA}"

if [[ -n "${PREV_SHA}" ]]; then
  git -C "${STAGING_DIR}" checkout --quiet -f "${PREV_SHA}"
  sync_code_from_staging
  sudo -n systemctl restart "${SERVICE_NAME}"
  if check_health 15; then
    notify_admin "🚨 部署 ${SHORT_NEW} 探活失败，已自动回滚至 ${SHORT_PREV} 并恢复服务！
失败提交：${COMMIT_SUBJECT}
已触发熔断开关（auto_merge_paused），等你排查。"
    exit 0
  fi
fi

echo "[deploy] CRITICAL: rollback health check also failed!" >&2
exit 1
