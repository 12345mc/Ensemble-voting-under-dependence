"""Acquire only the reviewed, hash-pinned public dataset archives."""

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.error import URLError
from urllib.request import urlopen
from zipfile import ZipFile


CACHE = Path(__file__).resolve().parents[3] / ".cache/external/raw"


@dataclass(frozen=True)
class SourceSpec:
    source_id: str
    version: str
    citation: str
    source_page: str
    url: str
    sha256: str
    archive_member: str
    target: str
    row_count: int
    license: str = "CC BY 4.0"

    @property
    def filename(self):
        return f"{self.source_id}.zip"


SOURCES = {
    spec.source_id: spec for spec in (
        SourceSpec(
            "uci-144", "1994 UCI original symbolic edition", "Hofmann (1994), 10.24432/C5NC77",
            "https://archive.ics.uci.edu/dataset/144/statlog+german+credit+data",
            "https://archive.ics.uci.edu/static/public/144/statlog+german+credit+data.zip",
            "e12d9d5def6845c0622634a1cd2ab87fa470668c4298f1ec52a4e403376a435b",
            "german.data", "Last column: 1 good, 2 bad", 1000,
        ),
        SourceSpec(
            "uci-17", "UCI original WDBC", "Wolberg et al. (1993), 10.24432/C5DW2B",
            "https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic",
            "https://archive.ics.uci.edu/static/public/17/breast+cancer+wisconsin+diagnostic.zip",
            "bc154869ef13f753f9e2b5a17e248cfe1ba4b6721db7c4da9f4880e40b05d3af",
            "wdbc.data", "Diagnosis: B benign, M malignant", 569,
        ),
    )
}


def verify_source(spec, *, cache_dir=CACHE):
    path = cache_dir / spec.filename
    if not path.is_file():
        raise ValueError(f"Missing {spec.source_id} archive. Run rl-query external fetch.")
    if sha256(path.read_bytes()).hexdigest() != spec.sha256:
        raise ValueError(f"Archive SHA-256 disagrees with {spec.source_id} source pin")
    with ZipFile(path) as archive:
        return archive.read(spec.archive_member)


def fetch_source(spec, *, cache_dir=CACHE):
    cache_dir.mkdir(parents=True, exist_ok=True)
    target = cache_dir / spec.filename
    if not target.exists():
        for attempt in range(2):
            try:
                with urlopen(spec.url, timeout=30) as response:
                    data = response.read(1_000_001)
                break
            except (OSError, URLError):
                if attempt == 1:
                    raise
        if sha256(data).hexdigest() != spec.sha256:
            raise ValueError(f"Download disagrees with {spec.source_id} source pin")
        with TemporaryDirectory(dir=cache_dir) as directory:
            staging = Path(directory) / spec.filename
            staging.write_bytes(data)
            staging.replace(target)
    return verify_source(spec, cache_dir=cache_dir)
