# Final datasets (DVC)

This folder is a DVC data registry for the final detection and segmentation datasets.

Project root:

```
/home/prasad-ganesh-bhakre/bhanu/projects/Bag_counting/bag-counting/dataset/dvc_datasets
```

## What is tracked

| Dataset | Path | Tracking file |
|---|---|---|
| Detection v1 | `detection/v1/bag_data_set_v2` | `detection/v1/bag_data_set_v2.dvc` |
| Detection live v1 | `detection/live_v1_/bag_live_v1` | `detection/live_v1_/bag_live_v1.dvc` |
| Segmentation shoulder v1 | `seg/BAG_DS_SEG_SHOULDER_V1` | `seg/BAG_DS_SEG_SHOULDER_V1.dvc` |

`git` stores only the small `.dvc` files and `.gitignore` entries. The actual image/label
files live in `.dvc/cache` locally and in the DVC remote (a Hugging Face Storage Bucket).

## How it works

```
dataset files  --dvc add-->  .dvc pointer (tracked by git)
                     |
                     +---->  .dvc/cache (local content)
                     +---->  dvc push -> remote (Hugging Face bucket)
```

- `dvc add <path>` hashes the data, stores content in the cache, and writes/updates `<path>.dvc`.
- `git commit` versions the pointer.
- `dvc push` uploads cached content to the Hugging Face Storage Bucket.
- `dvc pull` downloads the content matching the current git commit.

## Daily workflow

Check what changed:

```bash
cd /home/prasad-ganesh-bhakre/bhanu/projects/Bag_counting/bag-counting/dataset/dvc_datasets
dvc status
```

After editing or adding files inside a tracked dataset:

```bash
dvc add detection/v1/bag_data_set_v2
git commit -am "Update detection v1 dataset"
dvc push
```

Commit an unchanged dataset version to git (after a `dvc add`):

```bash
git status
git add <path>.dvc
git commit -m "Update dataset pointer"
dvc push
```

Restore the data for the current git commit on another machine / after a clone:

```bash
git clone -b dvc_files https://github.com/prasadchatrathi-code/Bag_counting_.git dvc_datasets
cd dvc_datasets
dvc pull
```

Simplest **pull-only** method (no S3 keys, no `~/.aws/config`):

```bash
git clone -b dvc_files https://github.com/prasadchatrathi-code/Bag_counting_.git dvc_datasets
cd dvc_datasets
hf auth login
mkdir -p .dvc/cache
hf buckets sync hf://buckets/prasad-vision/bag_counting_dvc/dvc-store .dvc/cache
dvc checkout
dvc status
```

Full details: `DVC_HF_GUIDE.md` section 2.8. This method downloads data only; pushing
new data from that device still requires the S3 setup below.

Restore an older version of a dataset:

```bash
git log --oneline -- seg/BAG_DS_SEG_SHOULDER_V1.dvc
git checkout <commit> -- seg/BAG_DS_SEG_SHOULDER_V1.dvc
dvc checkout
```

## Hugging Face remote

The remote is a Hugging Face **Storage Bucket** accessed through its S3-compatible
gateway. It is already configured as the default:

```
s3://bag_counting_dvc/dvc-store
endpointurl = https://prasad-vision.s3.hf.co
region      = us-east-1
profile     = hf-dvc
```

The committed `.dvc/config` contains only these non-secret settings. The S3 access key
and secret are in `.dvc/config.local` (git-ignored via `.dvc/.gitignore`):

```bash
dvc remote modify --local hf-bucket access_key_id <HFAK...>
dvc remote modify --local hf-bucket secret_access_key <secret>
```

The `hf-dvc` AWS profile in `~/.aws/config` enables path-style addressing (required by
the HF gateway) and disables the CRC32/aws-chunked checksums the gateway rejects:

```ini
[profile hf-dvc]
request_checksum_calculation = when_required
response_checksum_validation = when_required
s3 =
    addressing_style = path
```

Useful commands:

```bash
dvc push                 # upload cached content to the HF bucket
dvc pull                 # download content for the current commit
dvc status --cloud       # compare local cache with the bucket
dvc remote list
```

### Recreating the remote on another machine

1. Install S3 support: `uv tool install "dvc[s3]"` (or `pip install "dvc[s3]"`).
2. Recreate the `hf-dvc` profile in `~/.aws/config` as above.
3. Add the remote and its non-secret settings (these also come from `.dvc/config`
   after cloning the repo):

   ```bash
   dvc remote add -d hf-bucket s3://bag_counting_dvc/dvc-store
   dvc remote modify hf-bucket endpointurl https://prasad-vision.s3.hf.co
   dvc remote modify hf-bucket region us-east-1
   dvc remote modify hf-bucket profile hf-dvc
   ```

4. Add credentials locally (never commit them):

   ```bash
   dvc remote modify --local hf-bucket access_key_id <HFAK...>
   dvc remote modify --local hf-bucket secret_access_key <secret>
   ```

5. Download the data: `dvc pull`.

## Notes

- The local cache is `.dvc/cache` (currently ~4.9 GB). It is not tracked by git.
- Keep at least as much free disk space as the tracked data when updating datasets.
- If a label tool reports "read-only file", the cache type is linked; this project uses the
  default `copy` mode, so workspace files stay editable.
- This folder is its own git repository. Pointers are published on GitHub:
  - Repo: `https://github.com/prasadchatrathi-code/Bag_counting_`
  - Branch: `dvc_files`

  ```bash
  git push origin dvc_files
  ```
