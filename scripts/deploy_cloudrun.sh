#!/usr/bin/env bash
# Deploy asrserve to Google Cloud Run. Easiest from Google Cloud Shell (gcloud, git and
# Docker are already there):  git clone <repo> && cd speech-asr-deploy && ./scripts/deploy_cloudrun.sh
#
# Needs: a Google Cloud project with billing enabled (the free tier covers a demo),
# and GROQ_API_KEY in the environment the first time (it's stored in Secret Manager).
set -euo pipefail

PROJECT_ID="${PROJECT_ID:-$(gcloud config get-value project 2>/dev/null)}"
REGION="${REGION:-europe-west1}"            # Belgium, Tier 1 pricing
SERVICE="${SERVICE:-asrserve}"
REPO="${REPO:-asrserve}"
BUCKET="${BUCKET:-${PROJECT_ID}-asrserve-data}"   # keeps meetings across restarts; set BUCKET= to skip
IMAGE="${REGION}-docker.pkg.dev/${PROJECT_ID}/${REPO}/${SERVICE}:$(git rev-parse --short HEAD 2>/dev/null || date +%s)"

[ -n "$PROJECT_ID" ] || { echo "Set PROJECT_ID or run: gcloud config set project <id>"; exit 1; }
echo "Project $PROJECT_ID, region $REGION, image $IMAGE"

gcloud services enable run.googleapis.com cloudbuild.googleapis.com artifactregistry.googleapis.com \
  secretmanager.googleapis.com storage.googleapis.com --project "$PROJECT_ID"

gcloud artifacts repositories describe "$REPO" --location "$REGION" --project "$PROJECT_ID" >/dev/null 2>&1 ||
  gcloud artifacts repositories create "$REPO" --repository-format docker --location "$REGION" --project "$PROJECT_ID"

# The API key lives in Secret Manager, never in the image or the repo.
if ! gcloud secrets describe groq-api-key --project "$PROJECT_ID" >/dev/null 2>&1; then
  [ -n "${GROQ_API_KEY:-}" ] || { echo "First run: export GROQ_API_KEY=... and run again"; exit 1; }
  printf '%s' "$GROQ_API_KEY" | gcloud secrets create groq-api-key --data-file=- --project "$PROJECT_ID"
fi
PROJECT_NUMBER="$(gcloud projects describe "$PROJECT_ID" --format='value(projectNumber)')"
RUNTIME_SA="${PROJECT_NUMBER}-compute@developer.gserviceaccount.com"
gcloud secrets add-iam-policy-binding groq-api-key --project "$PROJECT_ID" \
  --member "serviceAccount:${RUNTIME_SA}" --role roles/secretmanager.secretAccessor >/dev/null

gcloud builds submit --project "$PROJECT_ID" --config cloudbuild.yaml --substitutions "_IMAGE=${IMAGE}" .

STORAGE_FLAGS=()
# '@' separates variables because ASR_ALLOWED_MODELS itself contains commas (gcloud's ^@^ syntax).
ENV_VARS="ASR_MODEL_SIZE=base@ASR_ALLOWED_MODELS=tiny,base,small@MAX_AUDIO_MINUTES=10@UPLOADS_PER_HOUR=6@QUESTIONS_PER_HOUR=40@MAX_UPLOAD_MB=25"
if [ -n "$BUCKET" ]; then
  gcloud storage buckets describe "gs://${BUCKET}" >/dev/null 2>&1 ||
    gcloud storage buckets create "gs://${BUCKET}" --location "$REGION" --project "$PROJECT_ID" --uniform-bucket-level-access
  gcloud storage buckets add-iam-policy-binding "gs://${BUCKET}" \
    --member "serviceAccount:${RUNTIME_SA}" --role roles/storage.objectUser >/dev/null
  STORAGE_FLAGS=(--execution-environment gen2
    --add-volume "name=data,type=cloud-storage,bucket=${BUCKET}"
    --add-volume-mount "volume=data,mount-path=/data")
  ENV_VARS="${ENV_VARS}@MEETINGS_DIR=/data/meetings"
fi

gcloud run deploy "$SERVICE" --project "$PROJECT_ID" --region "$REGION" --image "$IMAGE" \
  --allow-unauthenticated \
  --cpu 2 --memory 4Gi --concurrency 4 --timeout 900 \
  --min-instances 0 --max-instances 1 \
  --set-env-vars "^@^${ENV_VARS}" \
  --set-secrets "GROQ_API_KEY=groq-api-key:latest" \
  "${STORAGE_FLAGS[@]}"

gcloud run services describe "$SERVICE" --project "$PROJECT_ID" --region "$REGION" --format 'value(status.url)'
