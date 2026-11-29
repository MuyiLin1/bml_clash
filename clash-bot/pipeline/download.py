"""Download VanguardX101/IL_Replay (about 1.9 GB of Parquet) to a directory on the cluster.

usage: python -m pipeline.download --root /path/to/data/il_replay [--only replays|actions]

Uses huggingface_hub; set HF_HOME if your home directory has a small quota. If the cluster's compute
nodes have no internet, run this on the login node.
"""
import argparse
from pathlib import Path

from huggingface_hub import snapshot_download

REPO = 'VanguardX101/IL_Replay'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', required=True, help='where to put the dataset')
    ap.add_argument('--only', choices=['replays', 'actions'], help='download just one table')
    ap.add_argument('--revision', default=None, help='pin a commit for reproducibility')
    a = ap.parse_args()

    patterns = ['manifest.json', 'SHA256SUMS', 'compatibility.json', 'README.md']
    tables = [a.only] if a.only else ['replays', 'actions']
    patterns += [f'{t}/*.parquet' for t in tables]
    root = Path(a.root)
    root.mkdir(parents=True, exist_ok=True)
    path = snapshot_download(repo_id=REPO, repo_type='dataset', local_dir=str(root),
                             allow_patterns=patterns, revision=a.revision)
    n = {t: len(list((root / t).glob('*.parquet'))) for t in tables}
    print(f'Downloaded to {path}: ' + ', '.join(f'{t}: {k} files' for t, k in n.items()))
    print('Check integrity with:  cd', root, '&& sha256sum -c SHA256SUMS --ignore-missing')


if __name__ == '__main__':
    main()
