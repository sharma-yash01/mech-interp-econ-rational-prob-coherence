"""Periodically copy local Job 1 artifacts and reports to one S3 prefix."""
import argparse
import json
import logging
import math
from pathlib import Path
import signal
import subprocess
from threading import Event
from urllib.parse import urlsplit


def settings(path):
    with path.open() as stream:
        config = json.load(stream)
    required = {"artifacts", "reports", "destination"}
    if not required <= config.keys() or set(config)-required-{"aws", "interval_seconds"}:
        raise ValueError("Sync configuration requires artifacts, reports and destination")
    location = urlsplit(config["destination"])
    if (location.scheme != "s3" or not location.netloc or not location.path.strip("/")
            or location.query or location.fragment or location.username or location.password):
        raise ValueError("Configure an S3 bucket and a nonempty run prefix")
    destination = config["destination"].rstrip("/")
    interval = float(config.get("interval_seconds", 300))
    if not math.isfinite(interval) or interval <= 0:
        raise ValueError("Sync interval must be positive and finite")
    sources = []
    for key in ("artifacts", "reports"):
        directory = Path(config[key]).expanduser()
        if not directory.is_dir() or directory.is_symlink():
            raise ValueError(f"Sync source {key} requires a local directory")
        sources.append((str(directory.resolve()), destination+"/"+key))
    return config.get("aws", "aws"), interval, sources


def sync(aws, sources, *, dry_run=False):
    complete = True
    for source, destination in sources:
        arguments = [aws, "s3", "sync", source, destination, "--no-follow-symlinks", "--no-progress",
                     "--exclude", "*.partial", "--exclude", "*.partial-*"]
        if dry_run:
            arguments.append("--dryrun")
        try:
            result = subprocess.run(arguments, start_new_session=True, capture_output=True, text=True, check=False)
        except OSError as exc:
            logging.error("Sync to %s failed. %s", destination, exc)
            complete = False
            continue
        if result.returncode:
            logging.error("Sync to %s exited %s. %s", destination, result.returncode, result.stderr.strip())
            complete = False
        elif dry_run and result.stdout.strip():
            logging.error("Pending operations for %s\n%s", destination, result.stdout.strip())
            complete = False
        else:
            logging.info("%s %s", "Verified" if dry_run else "Synced", destination)
    return complete


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        aws, interval, sources = settings(args.config)
    except (OSError, ValueError, TypeError) as exc:
        parser.error(str(exc))
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    stopping = Event()
    previous = {sig: signal.signal(sig, lambda *_: stopping.set()) for sig in (signal.SIGTERM, signal.SIGINT)}
    try:
        while not stopping.is_set():
            sync(aws, sources)
            stopping.wait(interval)
        copied = sync(aws, sources)
        clean = sync(aws, sources, dry_run=True)
        return 0 if copied and clean else 1
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)


if __name__ == "__main__":
    raise SystemExit(main())
