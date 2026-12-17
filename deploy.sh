#!/bin/bash
# =============================================================================
# SmartTrader — NAS Deploy Script
# =============================================================================
# Usage (first time or any update):
#   bash ~/SmartTrader/deploy.sh
#
# Default: git pull (when this folder is a checkout), build the image
# locally from Dockerfile.nas, refresh configs from that image, restart.
# No registry / CI image is involved, so what is on main is what runs.
#
# Options:
#   --no-pull   Build the source already on disk; skip git pull.
#               Also the escape hatch when this folder is not a git
#               checkout (builds the files as-is).
#   --pull      Explicit fallback: pull rdelomel/smarttrader:latest from
#               Docker Hub instead of building. Beware stale registry
#               images — this is no longer the default for that reason.
#   --local     Backwards compatible: use the existing local image as-is
#   --skip-pull (no git pull, no build, no registry pull).
#               SKIP_PULL=1 in the environment means the same.
#   --dry-run   Print the plan and exit without touching anything.
#
# .env, data/, logs/ and models/ are never overwritten. Configs are
# ALWAYS refreshed from the image on each deploy so repo config changes
# take effect; local overrides go in $BASE_DIR/config/ AFTER deploying,
# then: docker restart smarttrader
# =============================================================================

set -e

BASE_DIR="${BASE_DIR:-/home/rdelomel/SmartTrader}"
IMAGE="rdelomel/smarttrader:latest"
CONTAINER="smarttrader"

MODE="build"          # build | pull | local
GIT_PULL=1
DRY_RUN=0
if [ "${SKIP_PULL:-0}" = "1" ]; then
  MODE="local"
  GIT_PULL=0
fi
for arg in "$@"; do
  case "$arg" in
    --local|--skip-pull) MODE="local"; GIT_PULL=0 ;;
    --pull)              MODE="pull";  GIT_PULL=0 ;;
    --no-pull)           GIT_PULL=0 ;;
    --dry-run)           DRY_RUN=1 ;;
    --help|-h)
      sed -n '2,30p' "$0"
      exit 0
      ;;
    *) echo "❌ Unknown argument: $arg (expected --no-pull, --pull, --local or --dry-run)"; exit 1 ;;
  esac
done

echo ""
echo "🚀 SmartTrader Deploy"
echo "================================"
echo "Mode: $MODE (git pull: $GIT_PULL, dry run: $DRY_RUN)"

if [ "$DRY_RUN" = "1" ]; then
  case "$MODE" in
    build)
      [ "$GIT_PULL" = "1" ] && echo "Would: git -C $BASE_DIR pull --ff-only"
      echo "Would: docker build -f $BASE_DIR/Dockerfile.nas -t $IMAGE $BASE_DIR"
      ;;
    pull)  echo "Would: docker pull $IMAGE" ;;
    local) echo "Would: use existing local image $IMAGE" ;;
  esac
  echo "Would: refresh $BASE_DIR/config/ from image (recursive), restart $CONTAINER"
  exit 0
fi

# ── 1. Check .env exists ───────────────────────────────────────────────
if [ ! -f "$BASE_DIR/.env" ]; then
  echo "❌ ERROR: $BASE_DIR/.env not found."
  echo "   Create it with your API keys before deploying."
  exit 1
fi
echo "✅ .env found"

# ── 2. Create data folders if missing ─────────────────────────────────
mkdir -p "$BASE_DIR"/{data,logs,models,config}
echo "✅ Data folders ready"

# ── 3. Get the image BEFORE stopping the old container ────────────────
# A failed pull/build must leave the running container untouched.
case "$MODE" in
  build)
    if [ "$GIT_PULL" = "1" ]; then
      if [ -d "$BASE_DIR/.git" ]; then
        echo "⬇️  git pull..."
        if ! git -C "$BASE_DIR" pull --ff-only; then
          echo "❌ ERROR: git pull failed (dirty tree or diverged branch?)."
          echo "   Fix the checkout, or build the source on disk: bash deploy.sh --no-pull"
          exit 1
        fi
      else
        echo "❌ ERROR: $BASE_DIR is not a git checkout, so there is nothing to pull."
        echo "   Clone the repo there, or build the files as-is: bash deploy.sh --no-pull"
        exit 1
      fi
    fi
    if [ ! -f "$BASE_DIR/Dockerfile.nas" ]; then
      echo "❌ ERROR: $BASE_DIR/Dockerfile.nas not found — cannot build locally."
      echo "   Registry fallback: bash deploy.sh --pull"
      exit 1
    fi
    echo "🔨 Building image locally..."
    docker build -f "$BASE_DIR/Dockerfile.nas" -t "$IMAGE" "$BASE_DIR"
    echo "✅ Image built"
    ;;
  pull)
    echo "📥 Pulling registry image (explicit --pull fallback)..."
    docker pull "$IMAGE"
    echo "✅ Image pulled"
    ;;
  local)
    echo "⏭️  Using existing local image $IMAGE (no build, no pull)"
    if ! docker image inspect "$IMAGE" >/dev/null 2>&1; then
      echo "❌ ERROR: local image $IMAGE not found."
      echo "   Build it via the default deploy: bash deploy.sh"
      exit 1
    fi
    ;;
esac

# ── 4. Stop + remove old container ────────────────────────────────────
if docker ps -a --format '{{.Names}}' | grep -q "^${CONTAINER}$"; then
  echo "🔄 Stopping old container..."
  docker stop "$CONTAINER" 2>/dev/null || true
  docker rm   "$CONTAINER" 2>/dev/null || true
  echo "✅ Old container removed"
else
  echo "ℹ️  No existing container found"
fi

# ── 5. Extract configs from image, recursively incl. config/v2/ ───────
# (host config/ is mounted over /app/config, so anything not copied here,
#  e.g. config/v2/live_strategy.yaml, would be hidden from the container)
echo "📄 Refreshing configs from image..."
docker run --rm \
  -v "$BASE_DIR/config:/output" \
  --entrypoint sh "$IMAGE" \
  -c "cp -r /app/config/. /output/ && echo ok" \
  && echo "✅ Configs refreshed" \
  || { echo "❌ Config extraction failed — check image and retry"; exit 1; }

# ── 6. Start container ─────────────────────────────────────────────────
echo "📦 Starting container..."
docker run -d \
  --name "$CONTAINER" \
  --restart unless-stopped \
  --env-file "$BASE_DIR/.env" \
  -p 8000:8000 \
  -v "$BASE_DIR/data:/app/data" \
  -v "$BASE_DIR/logs:/app/logs" \
  -v "$BASE_DIR/models:/app/models" \
  -v "$BASE_DIR/config:/app/config:ro" \
  --memory=1536m \
  --cpus=1.0 \
  "$IMAGE"
echo "✅ Container started"

# ── 7. Done ────────────────────────────────────────────────────────────
echo ""
echo "✅ SmartTrader is running!"
echo "   Dashboard : http://$(hostname -I | awk '{print $1}'):8000"
echo "   Logs      : docker logs $CONTAINER -f"
echo "   Config    : $BASE_DIR/config/"
echo ""
