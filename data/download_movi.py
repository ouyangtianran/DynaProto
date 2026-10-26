#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Download MOVi-E 256x256 (TFDS format) from kubric-public bucket via HTTP.

Usage:
  python data/download_movi.py --output_dir /path/to/tensorflow_datasets
"""

import argparse
import os
import pathlib
import sys
import time

import requests

BASE_LIST_URL = "https://storage.googleapis.com/storage/v1/b/kubric-public/o"
PREFIX = "tfds/movi_e/256x256/1.0.0/"
TFDS_PREFIX_TO_STRIP = "tfds/"


def download_one_file(item, output_dir):
    name = item["name"]

    if name.endswith("/") and int(item.get("size", "0")) == 0:
        print(f"[skip] {name} (directory placeholder)")
        return

    if name.startswith(TFDS_PREFIX_TO_STRIP):
        rel_path = name[len(TFDS_PREFIX_TO_STRIP) :]  # movi_e/256x256/1.0.0/...
    else:

        rel_path = name

    local_path = os.path.join(output_dir, rel_path)
    local_path = os.path.abspath(local_path)

    pathlib.Path(os.path.dirname(local_path)).mkdir(parents=True, exist_ok=True)

    if os.path.exists(local_path):
        size_on_disk = os.path.getsize(local_path)
        remote_size = int(item.get("size", "0"))
        if remote_size == size_on_disk:
            print(f"[exists] {rel_path} (same size, skip)")
            return
        else:
            print(f"[warn] {rel_path} exists but size differs, re-downloading...")

    url = item["mediaLink"]
    print(f"[download] {rel_path}")
    with requests.get(url, stream=True) as r:
        r.raise_for_status()
        tmp_path = local_path + ".part"
        with open(tmp_path, "wb") as f:
            for chunk in r.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    f.write(chunk)
        os.replace(tmp_path, local_path)
    print(f"[done] {rel_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output_dir",
        type=str,
        required=True,
        help="Root TFDS directory, e.g. /path/to/tensorflow_datasets",
    )
    args = parser.parse_args()

    output_dir = os.path.abspath(args.output_dir)
    pathlib.Path(output_dir).mkdir(parents=True, exist_ok=True)
    print(f"TFDS root: {output_dir}")
    print(f"Prefix   : {PREFIX}")

    session = requests.Session()
    params = {"prefix": PREFIX}
    page = 1
    total_files = 0

    while True:
        print(f"\n=== Listing page {page} ===")
        resp = session.get(BASE_LIST_URL, params=params)
        try:
            resp.raise_for_status()
        except Exception as e:
            print("Error when listing objects:", e, file=sys.stderr)
            print("Response text:", resp.text[:500], file=sys.stderr)
            sys.exit(1)

        data = resp.json()
        items = data.get("items", [])
        if not items:
            print("No items on this page.")
        for item in items:
            download_one_file(item, output_dir)
            total_files += 1

        token = data.get("nextPageToken")
        if not token:
            print("\nNo more pages.")
            break

        params["pageToken"] = token
        page += 1

        time.sleep(0.3)

    print(f"\nAll done. Total objects processed: {total_files}")
    print("Files are under:", os.path.join(output_dir, "movi_e/256x256/1.0.0"))


if __name__ == "__main__":
    main()
