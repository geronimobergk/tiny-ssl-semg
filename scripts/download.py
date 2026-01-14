"""
Download NinaPro DB2 preprocessed zips and extract them into a raw data directory.

Defaults match the original module:
- Base URL: https://ninapro.hevs.ch/files/DB2_Preproc/
- Files: DB2_s{subject_id}.zip

Examples
--------
# Download subjects 1-10 into ./data/raw
python download_ninapro_db2.py --raw-dir ./data/raw --subjects 1-10

# Download a few subjects, keep zips, use more workers
python download_ninapro_db2.py --raw-dir ./data/raw --subjects 1,3,7 --keep-zip --workers 8
"""

from __future__ import annotations

import argparse
import logging
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Iterable

import requests
from tqdm import tqdm

LOG = logging.getLogger("download_db2")

DB2_BASE_URL = "https://ninapro.hevs.ch/files/DB2_Preproc/"
DB2_FILE_TEMPLATE = "DB2_s{subject_id}.zip"
SUBJECT_MIN, SUBJECT_MAX = 1, 40


def parse_subjects(spec: str) -> list[int]:
    """Parse '1-10', '1,2,5', or '1-3,7,10-12' into a sorted unique list."""
    if not spec:
        return []
    out: set[int] = set()
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            lo, hi = int(a), int(b)
            if hi < lo:
                lo, hi = hi, lo
            out.update(range(lo, hi + 1))
        else:
            out.add(int(part))
    return sorted(out)


def existing_subjects(raw_dir: Path) -> set[int]:
    """Best-effort: treat any 'S<id>' or 's<id>' folder as existing."""
    if not raw_dir.exists():
        return set()
    out: set[int] = set()
    for p in raw_dir.iterdir():
        if not p.is_dir():
            continue
        name = p.name
        if (name.startswith("S") or name.startswith("s")) and name[1:].isdigit():
            out.add(int(name[1:]))
    return out


def remote_size(url: str, timeout: int) -> int | None:
    try:
        r = requests.head(url, timeout=timeout, allow_redirects=True)
        if r.status_code == 200 and "Content-Length" in r.headers:
            return int(r.headers["Content-Length"])
    except Exception:
        return None
    return None


def download_file(
    url: str,
    out_path: Path,
    *,
    timeout: int = 30,
    retries: int = 3,
    chunk_size: int = 1024 * 64,
) -> bool:
    out_path = Path(out_path)
    tmp_path = out_path.with_suffix(out_path.suffix + ".part")

    for attempt in range(1, retries + 1):
        try:
            total = remote_size(url, timeout)

            if (
                out_path.exists()
                and total is not None
                and out_path.stat().st_size == total
            ):
                LOG.info("Skip %s (size matches)", out_path.name)
                return True

            if tmp_path.exists():
                tmp_path.unlink()

            with requests.get(url, stream=True, timeout=timeout) as r:
                r.raise_for_status()
                total_bytes = int(r.headers.get("Content-Length") or 0) or None
                with (
                    tqdm(
                        total=total_bytes,
                        unit="B",
                        unit_scale=True,
                        desc=out_path.name,
                        leave=False,
                    ) as pbar,
                    open(tmp_path, "wb") as f,
                ):
                    for chunk in r.iter_content(chunk_size=chunk_size):
                        if not chunk:
                            continue
                        f.write(chunk)
                        pbar.update(len(chunk))

            tmp_path.replace(out_path)

            if total is not None and out_path.stat().st_size != total:
                raise IOError("Downloaded file size does not match Content-Length")

            return True
        except KeyboardInterrupt:
            raise
        except Exception as exc:
            LOG.warning("Attempt %d failed for %s: %s", attempt, url, exc)
            time.sleep(2**attempt)

    LOG.error("Failed to download %s after %d attempts", url, retries)
    return False


def extract_zip(zip_path: Path, dest_dir: Path) -> bool:
    try:
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(dest_dir)
        return True
    except zipfile.BadZipFile:
        LOG.error("Bad zip: %s", zip_path)
        return False


def download_subject(
    subject_id: int,
    *,
    base_url: str,
    dest_dir: Path,
    timeout: int,
    retries: int,
    chunk_size: int,
) -> tuple[int, Path, bool]:
    name = DB2_FILE_TEMPLATE.format(subject_id=subject_id)
    url = base_url.rstrip("/") + "/" + name
    out_file = dest_dir / name
    ok = download_file(
        url, out_file, timeout=timeout, retries=retries, chunk_size=chunk_size
    )
    return subject_id, out_file, ok


def download_and_extract(
    *,
    raw_dir: Path,
    subject_ids: Iterable[int],
    base_url: str = DB2_BASE_URL,
    workers: int = 4,
    keep_zip: bool = False,
    skip_existing: bool = True,
    timeout: int = 30,
    retries: int = 3,
    chunk_size: int = 1024 * 64,
) -> None:
    raw_dir = Path(raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)

    subject_ids = sorted(set(int(s) for s in subject_ids))
    if not subject_ids:
        raise ValueError("No subjects provided.")
    invalid = [s for s in subject_ids if s < SUBJECT_MIN or s > SUBJECT_MAX]
    if invalid:
        raise ValueError(
            f"DB2 subjects must be in {SUBJECT_MIN}-{SUBJECT_MAX}, got {invalid}"
        )

    if skip_existing:
        exist = existing_subjects(raw_dir)
        remaining = [s for s in subject_ids if s not in exist]
        if not remaining:
            LOG.info(
                "All requested subjects appear to exist under %s; nothing to do.",
                raw_dir,
            )
            return
        subject_ids = remaining

    max_workers = max(1, int(workers))
    results: list[tuple[int, Path, bool]] = []

    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        futs = {
            ex.submit(
                download_subject,
                s,
                base_url=base_url,
                dest_dir=raw_dir,
                timeout=timeout,
                retries=retries,
                chunk_size=chunk_size,
            ): s
            for s in subject_ids
        }
        for fut in tqdm(
            as_completed(futs), total=len(futs), desc="Subjects", unit="subj"
        ):
            s = futs[fut]
            try:
                results.append(fut.result())
            except Exception as exc:
                LOG.error("Download crashed for subject %d: %s", s, exc)
                results.append(
                    (s, raw_dir / DB2_FILE_TEMPLATE.format(subject_id=s), False)
                )

    for s, zip_path, ok in results:
        if not ok:
            LOG.warning("Skip extraction for subject %d", s)
            continue
        LOG.info("Extract %s", zip_path.name)
        extracted = extract_zip(zip_path, raw_dir)
        if extracted and not keep_zip:
            zip_path.unlink(missing_ok=True)

    ok_count = sum(1 for _, _, ok in results if ok)
    LOG.info("DB2 done: %d/%d downloads successful.", ok_count, len(results))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument(
        "--raw-dir", type=Path, required=True, help="Destination raw directory"
    )
    p.add_argument(
        "--subjects", type=str, required=True, help="e.g. 1-10 or 1,3,7 or 1-3,8"
    )
    p.add_argument("--base-url", type=str, default=DB2_BASE_URL)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--keep-zip", action="store_true")
    p.add_argument(
        "--no-skip-existing", action="store_true", help="Do not skip existing subjects"
    )
    p.add_argument("--timeout", type=int, default=30)
    p.add_argument("--retries", type=int, default=3)
    p.add_argument("--chunk-size", type=int, default=1024 * 64)
    p.add_argument("-v", "--verbose", action="count", default=0)
    args = p.parse_args()

    logging.basicConfig(
        level=logging.DEBUG
        if args.verbose >= 2
        else logging.INFO
        if args.verbose >= 1
        else logging.WARNING,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    download_and_extract(
        raw_dir=args.raw_dir,
        subject_ids=parse_subjects(args.subjects),
        base_url=args.base_url,
        workers=args.workers,
        keep_zip=args.keep_zip,
        skip_existing=not args.no_skip_existing,
        timeout=args.timeout,
        retries=args.retries,
        chunk_size=args.chunk_size,
    )


if __name__ == "__main__":
    main()
