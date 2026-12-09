# DVC + Hugging Face Storage Bucket — Operations Guide

This guide explains how to push new data, retrieve the latest (or an older) version,
and inspect the data on Hugging Face, with copy-paste commands and the full pipeline.

---

## 0. Project and remote at a glance

| Item | Value |
|---|---|
| DVC repo root | `/home/prasad-ganesh-bhakre/bhanu/projects/Bag_counting/bag-counting/dataset/dvc_datasets` |
| Default remote | `hf-bucket` |
| Remote URL | `s3://bag_counting_dvc/dvc-store` |
| S3 endpoint | `https://prasad-vision.s3.hf.co` |
| Region | `us-east-1` |
| Addressing style | `path` (required by HF) |
| AWS profile | `hf-dvc` (in `~/.aws/config`) |
| HF namespace | `prasad-vision` |
| HF bucket name | `bag_counting_dvc` |
| HF bucket page | <https://huggingface.co/buckets/prasad-vision/bag_counting_dvc> |
| Credentials | `.dvc/config.local` (git-ignored, local only) |

Tracked datasets:

| Dataset | Path | Pointer file |
|---|---|---|
| Detection v1 | `detection/v1/bag_data_set_v2` | `detection/v1/bag_data_set_v2.dvc` |
| Detection live v1 | `detection/live_v1_/bag_live_v1` | `detection/live_v1_/bag_live_v1.dvc` |
| Segmentation shoulder v1 | `seg/BAG_DS_SEG_SHOULDER_V1` | `seg/BAG_DS_SEG_SHOULDER_V1.dvc` |

---

## 1. How to push new data to Hugging Face

### 1.1 Modify files in an existing dataset

```bash
cd /home/prasad-ganesh-bhakre/bhanu/projects/Bag_counting/bag-counting/dataset/dvc_datasets

# 1. (do your edits: add/remove/replace images, labels, etc.)

# 2. Show what changed
dvc status

# 3. Re-hash the dataset and update its .dvc pointer
dvc add detection/v1/bag_data_set_v2

# 4. Commit the updated pointer file to git
git add -A
git commit -m "Update detection v1 dataset"

# 5. Upload the new/changed cache objects to the HF bucket
dvc push

# 6. Verify everything is uploaded
dvc status --cloud
```

`dvc status --cloud` prints `new:` lines for anything still missing from the bucket.
When it prints nothing (or "up to date"), the push is complete.

> `core.autostage = true` is enabled in `.dvc/config`, so `dvc add` already stages the
> `.dvc` pointer and `.gitignore` for you. `git add -A` is still safe to run.

### 1.2 Add a brand-new dataset

```bash
cd /home/prasad-ganesh-bhakre/bhanu/projects/Bag_counting/bag-counting/dataset/dvc_datasets

# 1. Put the new folder inside the repo (example)
mkdir -p detection/v2/new_dataset
# copy your images/labels into detection/v2/new_dataset/

# 2. Start tracking it
dvc add detection/v2/new_dataset

# 3. Commit the pointer file + DVC-generated .gitignore
git add detection/v2/new_dataset.dvc detection/v2/new_dataset/.gitignore
git commit -m "Add detection v2 dataset"

# 4. Upload
dvc push

# 5. Verify
dvc status --cloud
```

### 1.3 Push only one dataset

```bash
dvc push detection/v1/bag_data_set_v2.dvc
# or
dvc push detection/live_v1_/bag_live_v1.dvc
# or
dvc push seg/BAG_DS_SEG_SHOULDER_V1.dvc
```

### 1.4 Push with more parallelism (large datasets)

```bash
dvc push -j 8
```

### 1.5 Push pipeline (summary)

```
edit files
   │
   ▼
dvc status                 # see what changed
   │
   ▼
dvc add <dataset>          # update .dvc pointer + local cache
   │
   ▼
git add -A && git commit   # version the pointer
   │
   ▼
dvc push                   # upload cache objects to HF bucket
   │
   ▼
dvc status --cloud         # confirm nothing is missing
```

---

## 2. How to retrieve the last version of the data

### 2.1 Same machine, current version

```bash
cd /home/prasad-ganesh-bhakre/bhanu/projects/Bag_counting/bag-counting/dataset/dvc_datasets

# Download missing cache objects AND restore the workspace files
dvc pull
```

If the workspace already has the data and you only want to undo local edits:

```bash
dvc checkout
```

`dvc checkout` restores files from the local cache to match the current `.dvc` pointers.
If the cache is missing locally, use `dvc pull` instead (it downloads from HF first).

### 2.2 Fresh clone on another machine

```bash
# 1. Clone the git repo (the small .dvc pointers, not the data)
git clone <your-git-repo-url> dvc_datasets
cd dvc_datasets

# 2. Recreate the AWS profile (once per machine)
mkdir -p ~/.aws
cat > ~/.aws/config <<'EOF'
[profile hf-dvc]
request_checksum_calculation = when_required
response_checksum_validation = when_required
s3 =
    addressing_style = path
EOF

# 3. Add the S3 credentials locally (once per machine; never commit)
dvc remote modify --local hf-bucket access_key_id 'HFAK...'
dvc remote modify --local hf-bucket secret_access_key '<secret>'

# 4. Download the data for the current commit
dvc pull
```

> The remote URL, endpoint, region, and profile are already in `.dvc/config`,
> so you do **not** need to re-add the remote after cloning.

### 2.3 Retrieve only one dataset

```bash
dvc pull detection/v1/bag_data_set_v2.dvc
# or
dvc pull seg/BAG_DS_SEG_SHOULDER_V1.dvc
```

### 2.4 Retrieve the latest pointers from git first

If the repo has a git remote and someone else pushed new data:

```bash
git pull          # get the newest .dvc pointer files
dvc pull          # download the data they reference
```

### 2.5 Retrieve an older version

```bash
cd /home/prasad-ganesh-bhakre/bhanu/projects/Bag_counting/bag-counting/dataset/dvc_datasets

# 1. Find the commit that changed the dataset pointer
git log --oneline -- seg/BAG_DS_SEG_SHOULDER_V1.dvc

# 2. Restore the old pointer
git checkout <commit-hash> -- seg/BAG_DS_SEG_SHOULDER_V1.dvc

# 3. Download the data for that old pointer
dvc pull seg/BAG_DS_SEG_SHOULDER_V1.dvc
```

To go back to the latest version:

```bash
git checkout HEAD -- seg/BAG_DS_SEG_SHOULDER_V1.dvc
dvc pull seg/BAG_DS_SEG_SHOULDER_V1.dvc
```

### 2.6 Retrieve pipeline (summary)

```
git pull / git checkout <commit>      # choose the pointer version
            │
            ▼
dvc pull [<target>]                   # download cache objects + checkout files
            │
            ▼
dvc status                            # confirm workspace matches pointers
```

### 2.7 Download on another machine WITHOUT the original local machine

**Yes, this works.** The original machine and its `.dvc/cache` are not needed.
The HF bucket is the authoritative copy.

> **Want the simplest pull-only method?** See **[2.8 Simple pull on another device (no S3 keys)](#28-simple-pull-on-another-device-no-s3-keys)**.
> It uses `hf auth login` + `hf buckets sync` and does not require `~/.aws/config` or S3 credentials.
> Use the S3/DVC method below when you also need to **push** new data from that device.

**What the target machine needs (S3/DVC method):**

1. The **git repo / `.dvc` pointer files** (they are tiny — the data is not in git).
2. The **S3 credentials** for the bucket.
3. The `~/.aws/config` profile shown in section 2.2.
4. DVC with S3 support: `uv tool install "dvc[s3]"`.

It does **not** need the original workspace files or the original `.dvc/cache`.

#### Clone from the published git repo (recommended)

The pointers are published on GitHub:

- Repository: `https://github.com/prasadchatrathi-code/Bag_counting_`
- Branch: `dvc_files`

```bash
git clone -b dvc_files https://github.com/prasadchatrathi-code/Bag_counting_.git dvc_datasets
cd dvc_datasets
# add ~/.aws/config profile + local S3 credentials (section 2.2)
dvc pull
```

#### If you cannot clone (copy the small metadata instead)

Copy only the small repo metadata to the other machine (USB, `scp`, `rsync`),
**excluding the big folders**:

```bash
# on the original machine — copy everything EXCEPT the data and cache,
# but KEEP the .dvc pointer files (they live inside detection/ and seg/)
rsync -av \
  --exclude '.dvc/cache/' \
  --exclude 'detection/v1/bag_data_set_v2/' \
  --exclude 'detection/live_v1_/bag_live_v1/' \
  --exclude 'seg/BAG_DS_SEG_SHOULDER_V1/' \
  /home/prasad-ganesh-bhakre/bhanu/projects/Bag_counting/bag-counting/dataset/dvc_datasets/ \
  user@other-machine:/path/to/dvc_datasets/
```

> Do **not** exclude the whole `detection/` or `seg/` folders — the `.dvc` pointer
> files are inside them. Exclude only the three tracked data directories.

Then on the other machine:

```bash
cd /path/to/dvc_datasets
# add ~/.aws/config profile + local S3 credentials (section 2.2)
dvc pull
```

Alternatively, export only git-tracked files (pointers, config, docs — no data):

```bash
# on the original machine
git archive --format=tar.gz -o /tmp/dvc_pointers.tar.gz HEAD

# on the other machine
mkdir dvc_datasets && tar -xzf dvc_pointers.tar.gz -C dvc_datasets
cd dvc_datasets
git init && git add -A && git commit -m "pointers"
# add ~/.aws/config profile + local S3 credentials
dvc pull
```

#### Disk space on the target machine

`dvc pull` first downloads objects into `.dvc/cache`, then copies them into the
workspace. With the default `copy` cache mode, plan for roughly **2× the dataset
size** free (e.g. ~11 GB for all three datasets combined). You can pull one
dataset at a time to reduce this:

```bash
dvc pull detection/v1/bag_data_set_v2.dvc
```

#### Sharing with someone else (read-only)

Generate a **Read** token at <https://huggingface.co/settings/tokens>, open its
dropdown → **Generate S3 credentials**, and give that person the read-only
`HFAK...` key + secret. Do **not** share your Write credentials. They then follow
the same steps (`git clone` + `~/.aws/config` + `dvc pull`).

### 2.8 Simple pull on another device (no S3 keys)

This is the easiest way to **download** the data on another machine. It uses the
Hugging Face CLI to copy the bucket's DVC cache into your local `.dvc/cache`, then
uses DVC to check out the files into the workspace.

**Why this is simpler:** no S3 access key/secret, no `~/.aws/config`, no `dvc[s3]`
remote credentials. You just log in with your normal Hugging Face account.

**Limitations:**
- **Pull/download only.** To push new/changed data from that device, use the S3/DVC
  setup in sections 2.2 and 2.7.
- You must have access to the private bucket (logged in as the bucket owner, or as a
  user who has access).

#### Step 1 — Install tools

```bash
# DVC (for checkout/status; S3 extra not required for this method)
uv tool install dvc
# or: pip install dvc

# Hugging Face CLI (provides `hf`)
uv tool install "huggingface_hub[cli]"
# or: pip install "huggingface_hub[cli]"

dvc version
hf version
```

#### Step 2 — Clone the pointer repo

```bash
git clone -b dvc_files https://github.com/prasadchatrathi-code/Bag_counting_.git dvc_datasets
cd dvc_datasets
```

This gives you the small `.dvc` pointer files (no dataset content yet).

#### Step 3 — Log in to Hugging Face

```bash
hf auth login
```

Use a token from <https://huggingface.co/settings/tokens> (a Read token is enough
for downloading). Verify:

```bash
hf auth whoami
```

#### Step 4 — Sync the bucket cache into the local DVC cache

```bash
mkdir -p .dvc/cache
hf buckets sync \
  hf://buckets/prasad-vision/bag_counting_dvc/dvc-store \
  .dvc/cache
```

This downloads the content-addressed DVC objects (images/labels/manifests) into
`.dvc/cache/files/md5/...`, matching the layout DVC expects. It is safe to re-run:
already-synced files are skipped.

Expected size: ~5.15 GB for all three datasets.

#### Step 5 — Check out the datasets into the workspace

```bash
dvc checkout
```

This materializes the tracked dataset folders from `.dvc/cache`:

- `detection/v1/bag_data_set_v2/`
- `detection/live_v1_/bag_live_v1/`
- `seg/BAG_DS_SEG_SHOULDER_V1/`

#### Step 6 — Verify

```bash
dvc status
dvc list . --dvc-only
find detection/v1/bag_data_set_v2 -maxdepth 2 -type d | sort | head
```

Expected:

```
Data and pipelines are up to date.
```

#### Notes

- The bucket is private, so `hf auth login` must be an account with access.
- `hf buckets sync` copies the whole `dvc-store` cache. To save space, you can sync
  first and then checkout only one dataset (checkout still needs the objects that
  dataset references to be present in the cache).
- If you later want full DVC remote integration (`dvc pull` / `dvc push` / `dvc status --cloud`),
  add the S3 credentials and `~/.aws/config` as described in section 2.2.

---

## 3. How to see the data on the Hugging Face page

### 3.1 Web UI

Open this URL in a browser where you are logged in as `prasad-vision`:

```
https://huggingface.co/buckets/prasad-vision/bag_counting_dvc
```

The bucket is **private**, so you must be signed in with the owning account.

Inside you will see the DVC cache layout:

```
dvc-store/
  files/
    md5/
      00/
        6646ee05e73e1b6a708009b974d555
      01/
        cc2f7da9a868cc14d1456d91587786
      ...
```

> **Why don't I see my image/label names?**
> DVC stores data by content hash, not by original filename. The bucket holds the
> hash-named blobs. The mapping from original paths to hashes lives in the `.dvc`
> pointer files (and the hash-named `.dir` files) tracked by git.
>
> To see the **real filenames**, use `dvc list` or `dvc pull` (section 3.3/3.4).
> This is expected behaviour, not a problem.

### 3.2 Inspect with the `hf` CLI

You are already logged in (`hf auth whoami` → `prasad-vision`).

```bash
# Bucket summary: visibility, size, file count
hf buckets info prasad-vision/bag_counting_dvc

# List all your buckets
hf buckets list

# List the top of the bucket
hf buckets list prasad-vision/bag_counting_dvc

# Recursive listing (first 30 files)
hf buckets list prasad-vision/bag_counting_dvc/dvc-store -R -h | head -30

# Save the full recursive listing
hf buckets list prasad-vision/bag_counting_dvc/dvc-store -R -h > /tmp/opencode/hf_files.txt
wc -l /tmp/opencode/hf_files.txt

# Tree view
hf buckets list prasad-vision/bag_counting_dvc/dvc-store --tree
```

If you are ever not logged in:

```bash
hf auth login
# paste a token from https://huggingface.co/settings/tokens
```

### 3.3 See the real dataset tree without downloading

`dvc list` understands the `.dir` files and shows original paths:

```bash
cd /home/prasad-ganesh-bhakre/bhanu/projects/Bag_counting/bag-counting/dataset/dvc_datasets

# Top-level DVC-tracked datasets
dvc list . --dvc-only

# Recursive listing of one dataset (real filenames)
dvc list . detection/v1/bag_data_set_v2 -R --size

# Other datasets
dvc list . detection/live_v1_/bag_live_v1 -R --size
dvc list . seg/BAG_DS_SEG_SHOULDER_V1 -R --size
```

### 3.4 Compare local cache with the bucket

```bash
cd /home/prasad-ganesh-bhakre/bhanu/projects/Bag_counting/bag-counting/dataset/dvc_datasets

# "new:" lines = present locally, missing from the bucket
dvc status --cloud
```

> Do not run this while a `dvc push` is running — it waits on the DVC lock and will
> fail with "Unable to acquire lock". Use `hf buckets info` to watch progress instead.

### 3.5 Raw S3 access (optional)

The bucket is S3-compatible, so the same credentials work with any S3 tool:

| Setting | Value |
|---|---|
| Endpoint | `https://prasad-vision.s3.hf.co` |
| Region | `us-east-1` |
| Path-style | required |
| Access key | `HFAK...` |
| Secret key | from the HF Write token's "Generate S3 credentials" |

Example with `s3fs`/`boto3`/AWS CLI:

```bash
aws s3 ls s3://bag_counting_dvc/dvc-store/ \
  --endpoint-url https://prasad-vision.s3.hf.co \
  --region us-east-1
```

(Requires path-style addressing and `when_required` checksums, same as the AWS profile.)

---

## 4. All commands — cheat sheet

### 4.1 Environment / verification

```bash
# DVC and plugin availability (must list "s3")
dvc version

# Show configured remotes (default marked)
dvc remote list

# Show committed remote config (no secrets)
cat .dvc/config

# Confirm credentials are local-only and ignored
git check-ignore -v .dvc/config.local
```

### 4.2 Local status

```bash
cd /home/prasad-ganesh-bhakre/bhanu/projects/Bag_counting/bag-counting/dataset/dvc_datasets

dvc status              # local workspace vs .dvc pointers
dvc status --cloud      # local cache vs remote bucket
git status              # pointer files vs git commits
```

### 4.3 Add / update / push

```bash
# Update an existing tracked dataset
dvc add <dataset-path>
git add -A
git commit -m "Update <dataset>"
dvc push

# Add a new dataset
dvc add <new-dataset-path>
git add <new-dataset-path>.dvc <new-dataset-path>/.gitignore
git commit -m "Add <new-dataset>"
dvc push

# Push one dataset only
dvc push <dataset-path>.dvc

# Push with parallelism
dvc push -j 8
```

### 4.4 Pull / restore / checkout

```bash
# Download missing cache + restore workspace (all datasets)
dvc pull

# One dataset
dvc pull <dataset-path>.dvc

# Restore workspace from local cache only
dvc checkout

# Restore an older pointer version
git log --oneline -- <dataset-path>.dvc
git checkout <commit> -- <dataset-path>.dvc
dvc pull <dataset-path>.dvc
```

### 4.5 Inspect on HF

```bash
# Summary (size, file count)
hf buckets info prasad-vision/bag_counting_dvc

# All buckets
hf buckets list

# Recursive file listing
hf buckets list prasad-vision/bag_counting_dvc/dvc-store -R -h

# Real dataset tree via DVC
dvc list . --dvc-only
dvc list . <dataset-path> -R --size
```

### 4.6 Git remote (published pointer repository)

The `.dvc` pointers are published on GitHub:

- Repository: `https://github.com/prasadchatrathi-code/Bag_counting_`
- Branch: `dvc_files`

```bash
# in the DVC repo
git remote -v                    # origin -> ...Bag_counting_.git
git push origin dvc_files        # publish pointer updates
```

On another machine:

```bash
git clone -b dvc_files https://github.com/prasadchatrathi-code/Bag_counting_.git dvc_datasets
```

The actual data stays in the HF **Storage Bucket**, not in the git repo. The GitHub
branch contains only pointers/config/docs (a few KB), so it is safe to keep public;
the private HF bucket still requires credentials.

---

## 5. One-time setup reference

### 5.1 Install DVC with S3 support

```bash
uv tool install "dvc[s3]"
# or: pip install "dvc[s3]"
```

### 5.2 `~/.aws/config` (required for HF's S3 gateway)

```ini
[profile hf-dvc]
request_checksum_calculation = when_required
response_checksum_validation = when_required
s3 =
    addressing_style = path
```

### 5.3 Add the remote (already done in this repo)

```bash
dvc remote add -d hf-bucket s3://bag_counting_dvc/dvc-store
dvc remote modify hf-bucket endpointurl https://prasad-vision.s3.hf.co
dvc remote modify hf-bucket region us-east-1
dvc remote modify hf-bucket profile hf-dvc
```

### 5.4 Add credentials locally (never commit)

```bash
dvc remote modify --local hf-bucket access_key_id 'HFAK...'
dvc remote modify --local hf-bucket secret_access_key '<secret>'
```

Generate the S3 credentials from a **Write** token:
<https://huggingface.co/settings/tokens> → token dropdown → **Generate S3 credentials**.

---

## 6. Troubleshooting

### "Unable to acquire lock"

Another DVC process is running, or a previous one was killed.

```bash
# Check for a running process first
pgrep -af 'bin/[d]vc '

# Only if nothing is running, remove stale locks
rm -f .dvc/tmp/lock .dvc/tmp/rwlock .dvc/tmp/rwlock.lock
```

### `expected 'url' for dictionary value @ data['remote']['gdrive']`

A stale remote section was left in `.dvc/config.local`. Delete that section
(e.g. remove the `['remote "gdrive"]'` block) and retry.

### Checksum / `x-amz-checksum` errors during push

Make sure the `hf-dvc` profile in `~/.aws/config` contains:

```ini
request_checksum_calculation = when_required
response_checksum_validation = when_required
```

Or export for the current shell:

```bash
export AWS_REQUEST_CHECKSUM_CALCULATION=when_required
export AWS_RESPONSE_CHECKSUM_VALIDATION=when_required
```

### `dvc push` ends with "N files failed to upload"

Usually a transient network/DNS drop. The local cache still has the objects, so simply
re-run the push — DVC uploads only the missing objects and skips the rest:

```bash
dvc push          # retries just the failed objects
dvc status --cloud
```

Example resolution: a 5.15 GB push failed on 2 objects and finished with exit 1;
`dvc push` again reported `2 files pushed` and then `dvc status --cloud` said
`Cache and remote 'hf-bucket' are in sync.`

> `hf buckets info` may briefly report a file count one less than the local cache.
> The authoritative check is `dvc status --cloud`, or a direct S3-side count.
> In this repo a direct object-by-object comparison showed 13,122 local = 13,122 remote.

### `ModuleNotFoundError: No module named 's3fs'`

Install S3 support for DVC:

```bash
uv tool install "dvc[s3]"
```

### Signature / endpoint errors

Confirm path-style addressing is active (`addressing_style = path`) and that the
endpoint is exactly `https://prasad-vision.s3.hf.co`.

---

## 7. Important notes

- **HF Storage Buckets are non-versioned.** Versioning of datasets is done by
  git (which commit of the `.dvc` pointer) + DVC content hashes. Do not overwrite
  or delete blobs in the bucket by hand — you will lose the ability to restore
  that content.
- **The bucket is private.** Keep it that way unless you intentionally want to
  share the data.
- **Secrets stay local.** `.dvc/config.local` is git-ignored. Never commit the
  `HFAK...` key or the secret.
- **The workspace files stay editable** because the local cache mode is `copy`
  (not `symlink`/`hardlink`), so label tools can write to them.
- **Free space:** keep at least as much free disk as the dataset you are updating.
