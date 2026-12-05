# Putting asrserve online

## 1. Push to GitHub

From the project folder on your machine (PowerShell):

```powershell
git status                      # .env, data/ and _to_delete/ must NOT be listed (they're in .gitignore)
git ls-files .env               # must print nothing; if it prints .env: git rm --cached .env
git checkout -b web-app-agent
git add -A
git commit -m "Web app, cross-meeting agent, hybrid retrieval, public-demo limits, Cloud Run deploy"
git push -u origin web-app-agent
```

Then open a pull request on GitHub and merge it into `master`. CI (`.github/workflows/ci.yml`)
runs lint, the 64 tests, the offline retrieval eval and a Docker build on every push.
Tagging a release (`git tag v1.0.0 && git push --tags`) also publishes the image to
`ghcr.io/hemanthpadala03/speech-asr-deploy`.

If the Groq key was ever committed or pasted somewhere public, rotate it at
console.groq.com/keys before going live.

## 2. Where to host it

The app is one container that needs about 2 GB of RAM with Whisper `base` loaded
(more for `small`), and a couple of CPU cores so transcription isn't painfully slow.

| Option | Cost | Machine | Good for | Catch |
|---|---|---|---|---|
| **Google Cloud Run** (recommended) | Free tier each month: 180,000 vCPU-seconds, 360,000 GiB-seconds, 2 million requests | Configurable per service; we use 2 vCPU / 4 GiB | A public link on your CV that costs nothing at demo traffic | Billing account (card) required. The first request after an idle period waits for the container to start |
| **Oracle Cloud Always Free VM** | Free, always on | Arm VM; the free-tier allowance is now 2 OCPU / 12 GB | Always-on demo, no cold starts | You run the server yourself: Docker, firewall, HTTPS (Caddy). Free-tier Arm capacity is sometimes unavailable in a region |
| **Your laptop + Cloudflare Tunnel** | Free | Your laptop | Showing it live in an interview today | Only online while your laptop is on and running |
| **Hugging Face Spaces (Docker)** | Docker Spaces now need a paid plan (PRO) | CPU Basic: 2 vCPU / 16 GB | If you already pay for PRO | Not free any more for new compute Spaces |
| **Render free plan** | Free | 0.1 CPU / 512 MB | Static sites, tiny APIs | Too small to load Whisper |

With 2 vCPU and 4 GiB, Cloud Run's free tier covers about 25 hours of busy instance time a
month. You're billed only while requests are being handled, and a demo uses a few minutes a day.

## 3. Deploy to Cloud Run (about 15 minutes)

1. Create a project at console.cloud.google.com and link a billing account.
   Then **Billing → Budgets & alerts**: create a budget of €5 with email alerts.
2. Open **Cloud Shell** (the `>_` icon, top right). It already has `gcloud`, `git` and Docker.
3. In Cloud Shell:

   ```bash
   git clone https://github.com/hemanthpadala03/speech-asr-deploy.git
   cd speech-asr-deploy
   gcloud config set project YOUR_PROJECT_ID
   export GROQ_API_KEY=gsk_...          # only needed the first time; stored in Secret Manager
   ./scripts/deploy_cloudrun.sh
   ```

   The script:
   - enables the APIs
   - creates an Artifact Registry repo
   - stores the key in Secret Manager
   - builds the image with Cloud Build (`cloudbuild.yaml`)
   - creates a Cloud Storage bucket for meetings
   - deploys

   It prints the public URL at the end.
4. Open the URL, click **Try the sample series**, ask a question. Put the URL in the README and on your CV.

To redeploy by hand after a change: `git pull && bash scripts/deploy_cloudrun.sh`.

### Deploy on every push (continuous deployment)

Cloud Shell doesn't follow GitHub on its own. A **Cloud Build trigger** connects the two.
On every push to `master`, it runs the tests, builds the image, pushes it and rolls it out
(`cloudbuild-deploy.yaml`). If the tests fail, nothing is deployed.

1. **Give the build's service account permission to deploy** (once, in Cloud Shell):
   ```bash
   PN=$(gcloud projects describe asrserve --format='value(projectNumber)')
   SA=${PN}-compute@developer.gserviceaccount.com
   for r in run.admin iam.serviceAccountUser artifactregistry.writer logging.logWriter; do
     gcloud projects add-iam-policy-binding asrserve --member serviceAccount:$SA --role roles/$r --quiet >/dev/null
   done
   ```
2. **Connect the repository.** In the console: **Cloud Build → Triggers → Connect repository →
   GitHub (Cloud Build GitHub App)**. Authorise it and select `hemanthpadala03/speech-asr-deploy`.
3. **Create the trigger.** **Create trigger** with these settings:
   - Event: *Push to a branch*
   - Branch: `^master$`
   - Configuration: *Cloud Build configuration file*, `cloudbuild-deploy.yaml`
   - Region: `europe-west1`
   - Service account: the compute account from step 1
4. **Push to `master`.** The build appears under **Cloud Build → History**, and the new
   revision is live about 10 minutes later.

The trigger only swaps the image. Memory, limits, the secret and the bucket stay as
`deploy_cloudrun.sh` set them, so a push can't change them by accident.

The same pipeline can run from GitHub Actions instead. Use Workload Identity Federation so
no Google key is stored in GitHub. The Cloud Build trigger is simpler because it's all
inside one cloud.

What the deploy sets, and why:

| Setting | Value | Why |
|---|---|---|
| `--cpu 2 --memory 4Gi` | | Whisper base plus the embedding model, with room for `small` |
| `--max-instances 1` | | Caps cost, and the in-memory rate limits and model cache stay consistent |
| `--min-instances 0` | | Scales to zero when nobody is using it, so it's free while idle |
| `--timeout 900` | | Long recordings can take minutes to transcribe |
| `ASR_ALLOWED_MODELS` | `tiny,base,small` | `medium` and `large` are too slow and too big for this instance |
| `MAX_AUDIO_MINUTES` | `10` | Bounds CPU time per upload |
| `UPLOADS_PER_HOUR` / `QUESTIONS_PER_HOUR` | `6` / `40` per IP | Protects your free Groq quota from one heavy visitor |
| Bucket mounted at `/data` | | Meetings and recordings survive restarts. Without it they vanish when the instance stops |
| `GROQ_API_KEY` from Secret Manager | | The key is never in the image, the repo or the logs |

## 4. Always-on alternative: Oracle Cloud VM

On an Ubuntu Arm VM (Always Free shape):

```bash
sudo apt-get update && sudo apt-get install -y docker.io git
git clone https://github.com/hemanthpadala03/speech-asr-deploy.git && cd speech-asr-deploy
cp env.example .env && nano .env        # GROQ_API_KEY=..., MAX_AUDIO_MINUTES=10, UPLOADS_PER_HOUR=6, QUESTIONS_PER_HOUR=40
sudo docker compose -f docker/docker-compose.yml up -d --build
```

Then open port 443 in the VM's security list, point a domain (or a free DuckDNS name) at the
VM's IP, and put Caddy in front for automatic HTTPS (`reverse_proxy localhost:8000`).
The image builds natively on Arm. faster-whisper and onnxruntime ship Arm wheels.

## 5. Quick share from your laptop (interviews)

```powershell
uvicorn asrserve.api.serve:app --port 8000
winget install Cloudflare.cloudflared      # once
cloudflared tunnel --url http://localhost:8000
```

`cloudflared` prints a temporary `https://….trycloudflare.com` link that works until you close it.

## Running costs to watch

- **Groq free tier.** Each question uses 2–5 model calls. The per-IP limits keep one visitor
  from using it all up.
- **Cloud Run.** Free at demo traffic. The budget alert tells you if something goes wrong.
- **Cloud Storage.** Meetings are small JSON files plus the uploaded audio. Delete old
  meetings in the UI, or add a lifecycle rule on the bucket to remove files after 30 days.
