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
files live in `.dvc/cache` locally and in the DVC remote (Google Drive).

## How it works

```
dataset files  --dvc add-->  .dvc pointer (tracked by git)
                     |
                     +---->  .dvc/cache (local content)
                     +---->  dvc push -> remote (Google Drive)
```

- `dvc add <path>` hashes the data, stores content in the cache, and writes/updates `<path>.dvc`.
- `git commit` versions the pointer.
- `dvc push` uploads cached content to Google Drive.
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
git clone <repo-url> dvc_datasets
cd dvc_datasets
dvc pull
```

Restore an older version of a dataset:

```bash
git log --oneline -- seg/BAG_DS_SEG_SHOULDER_V1.dvc
git checkout <commit> -- seg/BAG_DS_SEG_SHOULDER_V1.dvc
dvc checkout
```

## Google Drive remote setup (one time)

A Google Drive folder is used as the remote. You need the folder ID from its URL:
`https://drive.google.com/drive/folders/<FOLDER_ID>`.

```bash
cd /home/prasad-ganesh-bhakre/bhanu/projects/Bag_counting/bag-counting/dataset/dvc_datasets
dvc remote add -d gdrive gdrive://<FOLDER_ID>
git commit -am "Configure Google Drive remote"
```

Authentication, choose one:

- OAuth (opens a browser on first `dvc push`):

  ```bash
  dvc remote modify gdrive gdrive_use_service_account false
  ```

- Service account (works on a headless machine):

  ```bash
  dvc remote modify gdrive gdrive_use_service_account true
  dvc remote modify gdrive gdrive_service_account_json_file_path /path/to/service-account.json
  ```

Then upload the first snapshot:

```bash
dvc push
```

## Notes

- The local cache is `.dvc/cache` (currently ~4.9 GB). It is not tracked by git.
- Keep at least as much free disk space as the tracked data when updating datasets.
- If a label tool reports "read-only file", the cache type is linked; this project uses the
  default `copy` mode, so workspace files stay editable.
- This folder is its own git repository. To share the pointers, add a git remote:

  ```bash
  git remote add origin <git-repo-url>
  git push -u origin master
  ```
