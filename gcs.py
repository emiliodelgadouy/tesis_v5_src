"""Upload a dataset zip to Google Cloud Storage as a non-composite object optimized for fast sliced/parallel downloads.

Composite objects in GCS have no MD5 hash (only CRC32C), which prevents `gsutil` without compiled `crcmod` (e.g. Colab)
from running sliced downloads. Disabling parallel composite uploads produces a single non-composite object with MD5 and
`Accept-Ranges: bytes` intact, enabling fast multi-stream downloads via `gcloud storage`, `gsutil` and parallel HTTPS `curl`."""

from __future__ import annotations

import base64
import hashlib
import json
import shutil
import subprocess
import urllib.error
import urllib.request
from pathlib import Path

from . import convert

DEFAULT_BUCKET = "helen-data"
DEFAULT_PREFIX = "v5"
CONTENT_TYPE = "application/zip"


def gcs_uri(zip_path: Path, bucket: str = DEFAULT_BUCKET, prefix: str = DEFAULT_PREFIX) -> str:
    """Destination `gs://bucket/prefix/filename`."""
    clean_prefix = prefix.strip("/")
    rel = f"{clean_prefix}/{zip_path.name}" if clean_prefix else zip_path.name
    return f"gs://{bucket.strip('/')}/{rel}"


def https_url(uri: str) -> str:
    """Public HTTPS URL of a `gs://` object, or the same string if it is already HTTP(S)."""
    if uri.startswith("https://") or uri.startswith("http://"):
        return uri
    if not uri.startswith("gs://"):
        raise ValueError(f"URI GCS inválida: {uri!r}")
    return "https://storage.googleapis.com/" + uri[len("gs://") :]


def local_zip_info(path: Path) -> dict:
    """Exact byte size and MD5 (base64, matching GCS metadata) of a local file, streamed in 8 MiB chunks."""
    if not path.is_file():
        raise FileNotFoundError(f"No existe el archivo local: {path}")
    h = hashlib.md5()
    size = 0
    with path.open("rb") as handle:
        while chunk := handle.read(8 * 1024 * 1024):
            h.update(chunk)
            size += len(chunk)
    return {
        "path": str(path),
        "size_bytes": size,
        "size_gb": round(size / 1e9, 2),
        "md5_b64": base64.b64encode(h.digest()).decode("ascii"),
        "md5_hex": h.hexdigest(),
    }


def detect_cli() -> str:
    """Prefer `gcloud` (`gcloud storage`), falling back to `gsutil`."""
    if shutil.which("gcloud"):
        return "gcloud"
    if shutil.which("gsutil"):
        return "gsutil"
    raise FileNotFoundError("No se encontró `gcloud` ni `gsutil` en PATH. Instalar Google Cloud CLI antes de subir.")


def remote_metadata(uri: str, cli: str | None = None) -> dict | None:
    """Metadata of an existing GCS object (`size_bytes`, `md5_b64`, `component_count`, `content_type`, `content_encoding`), or None if absent."""
    tool = cli or detect_cli()
    if tool == "gcloud":
        proc = subprocess.run(["gcloud", "storage", "objects", "describe", uri, "--format=json"], capture_output=True, text=True)
        if proc.returncode != 0:
            if "not found" in proc.stderr.lower() or "matched no objects" in proc.stderr.lower() or "404" in proc.stderr:
                return None
            raise RuntimeError(f"Error consultando {uri}: {proc.stderr.strip()}")
        raw = json.loads(proc.stdout)
        return {
            "uri": uri,
            "size_bytes": int(raw["size"]),
            "md5_b64": raw.get("md5_hash") or raw.get("md5Hash"),
            "crc32c_b64": raw.get("crc32c_hash") or raw.get("crc32c"),
            "component_count": raw.get("component_count") or raw.get("componentCount"),
            "content_type": raw.get("content_type") or raw.get("contentType"),
            "content_encoding": raw.get("content_encoding") or raw.get("contentEncoding"),
            "storage_class": raw.get("storage_class") or raw.get("storageClass"),
        }
    proc = subprocess.run(["gsutil", "stat", uri], capture_output=True, text=True)
    if proc.returncode != 0:
        if "no urls matched" in proc.stderr.lower() or "not found" in proc.stderr.lower():
            return None
        raise RuntimeError(f"Error consultando {uri}: {proc.stderr.strip()}")
    parsed: dict[str, str] = {}
    for line in proc.stdout.splitlines():
        if ":" in line:
            key, val = line.split(":", 1)
            parsed[key.strip().lower()] = val.strip()
    md5_val = parsed.get("hash (md5)")
    crc_val = parsed.get("hash (crc32c)")
    comp = parsed.get("component-count")
    return {
        "uri": uri,
        "size_bytes": int(parsed["content-length"]),
        "md5_b64": md5_val,
        "crc32c_b64": crc_val,
        "component_count": int(comp) if comp is not None else None,
        "content_type": parsed.get("content-type"),
        "content_encoding": parsed.get("content-encoding"),
        "storage_class": parsed.get("storage class"),
    }


def upload_command(zip_path: Path, uri: str, *, cli: str | None = None, content_type: str = CONTENT_TYPE) -> list[str]:
    """Command that uploads `zip_path` as a non-composite object (MD5 enabled, no gzip transcoding, never overwrites)."""
    tool = cli or detect_cli()
    if tool == "gcloud":
        # Disabling parallel_composite_upload forces a regular non-composite object with MD5,
        # while keeping resumable chunked upload and avoiding any Content-Encoding transcoding.
        return [
            "gcloud", "storage", "cp",
            "--no-clobber",
            f"--content-type={content_type}",
            str(zip_path),
            uri,
        ]
    if tool == "gsutil":
        # parallel_composite_upload_threshold=0 forces a non-composite object with MD5.
        return [
            "gsutil",
            "-o", "GSUtil:parallel_composite_upload_threshold=0",
            "-h", f"Content-Type:{content_type}",
            "cp", "-n",
            str(zip_path),
            uri,
        ]
    raise ValueError(f"CLI desconocida: {tool!r}")


def upload_env(cli: str) -> dict[str, str]:
    """Environment overrides ensuring non-composite upload for `gcloud storage`."""
    import os

    env = os.environ.copy()
    if cli == "gcloud":
        env["CLOUDSDK_STORAGE_PARALLEL_COMPOSITE_UPLOAD_ENABLED"] = "False"
    return env


def upload(zip_path: Path, uri: str, *, dry_run: bool = True, cli: str | None = None) -> dict:
    """Uploads `zip_path` to `uri` as a non-composite object. Refuses to overwrite an existing object."""
    if not zip_path.is_file():
        raise FileNotFoundError(f"No existe el zip local: {zip_path}")
    tool = cli or detect_cli()
    cmd = upload_command(zip_path, uri, cli=tool)
    env = upload_env(tool)
    if dry_run:
        return {"status": "dry_run", "cli": tool, "command": " ".join(cmd), "uri": uri}
    existing = remote_metadata(uri, cli=tool)
    if existing is not None:
        raise convert.Incompatible(f"ya existe {uri} en GCS ({existing['size_bytes']} bytes); usar otro nombre en lugar de pisarlo")
    subprocess.run(cmd, env=env, check=True)
    return {"status": "subido", "cli": tool, "command": " ".join(cmd), "uri": uri}


def _bucket_and_object(uri: str) -> tuple[str, str]:
    if not uri.startswith("gs://"):
        raise ValueError(f"URI GCS inválida: {uri!r}")
    bucket, _, obj = uri[len("gs://") :].partition("/")
    if not bucket or not obj:
        raise ValueError(f"URI GCS sin objeto: {uri!r}")
    return bucket, obj


def make_public_command(uri: str, *, cli: str | None = None) -> list[str]:
    """Command that grants public read (`allUsers:objectViewer`) on the object so Colab can download without credentials."""
    tool = cli or detect_cli()
    if tool == "gcloud":
        return ["gcloud", "storage", "objects", "add-iam-policy-binding", uri, "--member=allUsers", "--role=roles/storage.objectViewer"]
    if tool == "gsutil":
        return ["gsutil", "acl", "ch", "-u", "AllUsers:R", uri]
    raise ValueError(f"CLI desconocida: {tool!r}")


def make_public_bucket_command(uri: str, *, cli: str | None = None) -> list[str]:
    """Fallback when the bucket uses uniform access: public read only for the object's folder prefix."""
    tool = cli or detect_cli()
    bucket, obj = _bucket_and_object(uri)
    prefix = obj.rsplit("/", 1)[0] if "/" in obj else ""
    resource = f"projects/_/buckets/{bucket}/objects/{prefix}/" if prefix else f"projects/_/buckets/{bucket}/objects/"
    title = f"public-read-{prefix.replace('/', '-') or 'root'}"
    condition = f'expression=resource.name.startsWith("{resource}"),title={title}'
    if tool == "gcloud":
        return [
            "gcloud", "storage", "buckets", "add-iam-policy-binding", f"gs://{bucket}",
            "--member=allUsers", "--role=roles/storage.objectViewer", f"--condition={condition}",
        ]
    if tool == "gsutil":
        return ["gsutil", "iam", "ch", "allUsers:objectViewer", f"gs://{bucket}"]
    raise ValueError(f"CLI desconocida: {tool!r}")


def make_public(uri: str, *, dry_run: bool = True, cli: str | None = None) -> dict:
    """Grants public read access to `uri` (or returns the command in dry-run mode).

    Tries object IAM first. If the bucket has uniform bucket-level access, falls back to a bucket binding
    limited to the object's folder so the rest of the bucket stays private.
    """
    tool = cli or detect_cli()
    cmd = make_public_command(uri, cli=tool)
    if dry_run:
        return {"status": "dry_run", "command": " ".join(cmd), "fallback": " ".join(make_public_bucket_command(uri, cli=tool))}
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode == 0:
        return {"status": "público", "command": " ".join(cmd), "alcance": "objeto"}
    err = (proc.stderr or proc.stdout or "").strip()
    uniform = any(token in err.lower() for token in ("uniform bucket-level access", "uniformbucketlevelaccess", "cannot get legacy acl", "bucket policy only"))
    if not uniform:
        raise RuntimeError(f"No se pudo hacer público {uri}: {err}")
    fallback = make_public_bucket_command(uri, cli=tool)
    subprocess.run(fallback, check=True)
    return {"status": "público", "command": " ".join(fallback), "alcance": "prefijo del bucket"}


def check_https_range(uri: str, expected_size: int) -> dict:
    """Checks via HTTP HEAD that the public URL serves `Accept-Ranges: bytes` with exact Content-Length."""
    url = https_url(uri)
    req = urllib.request.Request(url, method="HEAD")
    try:
        with urllib.request.urlopen(req, timeout=20) as resp:
            headers = {k.lower(): v for k, v in resp.headers.items()}
            length = int(headers.get("content-length") or 0)
            accept_ranges = headers.get("accept-ranges", "").lower()
            return {
                "url": url,
                "http_status": resp.status,
                "accept_ranges_bytes": accept_ranges == "bytes",
                "content_length_ok": length == expected_size,
                "content_encoding": headers.get("content-encoding") or "",
            }
    except urllib.error.HTTPError as exc:
        return {"url": url, "http_status": exc.code, "accept_ranges_bytes": False, "content_length_ok": False, "content_encoding": "", "error": str(exc)}
    except Exception as exc:
        return {"url": url, "http_status": None, "accept_ranges_bytes": False, "content_length_ok": False, "content_encoding": "", "error": str(exc)}


def verify_https_range(head: dict) -> dict[str, int]:
    """Checks that the public HTTPS URL can serve the zip in parallel byte ranges."""
    checks = {
        "HTTP distinto de 200": int(head.get("http_status") != 200),
        "sin Accept-Ranges bytes": int(not head.get("accept_ranges_bytes")),
        "Content-Length distinto del zip local": int(not head.get("content_length_ok")),
        "Content-Encoding presente (rompe rangos paralelos)": int(bool(head.get("content_encoding"))),
    }
    if any(checks.values()):
        bad = ", ".join(f"{k} ({v})" for k, v in checks.items() if v)
        extra = f"; {head['error']}" if head.get("error") else ""
        raise convert.Incompatible(f"la URL pública no sirve rangos para descarga paralela: {bad}{extra}")
    return checks


def _md5_from_goog_hash(value: str) -> str:
    for part in value.split(","):
        item = part.strip()
        if item.lower().startswith("md5="):
            return item.split("=", 1)[1].strip()
    return ""


def public_head(uri: str) -> dict:
    """HTTP HEAD of the public URL: status, size, byte ranges, Content-Encoding and MD5 if GCS sends it."""
    url = https_url(uri)
    req = urllib.request.Request(url, method="HEAD")
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            headers = {k.lower(): v for k, v in resp.headers.items()}
            goog = headers.get("x-goog-hash", "")
            return {
                "url": url,
                "http_status": resp.status,
                "size_bytes": int(headers.get("content-length") or 0),
                "accept_ranges_bytes": headers.get("accept-ranges", "").lower() == "bytes",
                "content_encoding": headers.get("content-encoding") or "",
                "md5_b64": _md5_from_goog_hash(goog),
                "etag": (headers.get("etag") or "").strip('"'),
            }
    except urllib.error.HTTPError as exc:
        return {"url": url, "http_status": exc.code, "size_bytes": 0, "accept_ranges_bytes": False, "content_encoding": "", "md5_b64": "", "etag": "", "error": str(exc)}
    except Exception as exc:
        return {"url": url, "http_status": None, "size_bytes": 0, "accept_ranges_bytes": False, "content_encoding": "", "md5_b64": "", "etag": "", "error": str(exc)}


def verify_public_head(head: dict) -> dict[str, int]:
    """Checks that Colab can download the zip anonymously and in parallel byte ranges."""
    checks = {
        "HTTP distinto de 200": int(head.get("http_status") != 200),
        "sin Accept-Ranges bytes": int(not head.get("accept_ranges_bytes")),
        "Content-Length ausente": int(not head.get("size_bytes")),
        "Content-Encoding presente (rompe rangos paralelos)": int(bool(head.get("content_encoding"))),
    }
    if any(checks.values()):
        bad = ", ".join(f"{k} ({v})" for k, v in checks.items() if v)
        extra = f"; {head['error']}" if head.get("error") else ""
        hint = " Subir el zip con 08_upload_zip_to_gcs (DRY_RUN = False) y dejar lectura pública." if head.get("http_status") in (None, 403, 404) else ""
        raise convert.Incompatible(f"la URL pública no sirve el zip: {bad}{extra}.{hint}")
    return checks


_PARALLEL_MIN_BYTES = 64 * 1024 * 1024
_PARALLEL_PARTS = 8


def _download_curl_parallel(url: str, dest: Path, size: int, *, parts: int = _PARALLEL_PARTS) -> bool:
    """Parallel HTTP range download. Returns False so the caller can fall back to a single stream."""
    curl = shutil.which("curl")
    if curl is None or size < _PARALLEL_MIN_BYTES:
        return False
    chunk = size // parts
    ranges = [(i * chunk, size - 1 if i == parts - 1 else (i + 1) * chunk - 1) for i in range(parts)]
    parts_dir = dest.parent / (dest.name + ".parts")
    shutil.rmtree(parts_dir, ignore_errors=True)
    parts_dir.mkdir(parents=True, exist_ok=True)
    print(f"descarga paralela {parts}x ({size / 1e9:.2f} GB)", flush=True)
    procs: list[tuple[subprocess.Popen, Path, int]] = []
    try:
        for idx, (start, end) in enumerate(ranges):
            part = parts_dir / f"{idx:02d}"
            proc = subprocess.Popen([curl, "-L", "--fail", "--retry", "5", "--retry-delay", "2", "-s", "-S", "-r", f"{start}-{end}", "-o", str(part), url])
            procs.append((proc, part, end - start + 1))
        for proc, part, expected in procs:
            if proc.wait() != 0 or not part.is_file() or part.stat().st_size != expected:
                return False
        with dest.open("wb") as out:
            for _, part, _ in procs:
                with part.open("rb") as handle:
                    shutil.copyfileobj(handle, out, 8 * 1024 * 1024)
        return dest.stat().st_size == size
    finally:
        for proc, _, _ in procs:
            if proc.poll() is None:
                proc.kill()
        shutil.rmtree(parts_dir, ignore_errors=True)


def _download_stream(url: str, dest: Path) -> None:
    curl = shutil.which("curl")
    if curl is not None:
        subprocess.run([curl, "-L", "--fail", "--retry", "5", "--retry-delay", "2", "--progress-bar", "-o", str(dest), url], check=True)
        return
    req = urllib.request.Request(url)
    with urllib.request.urlopen(req, timeout=60) as resp, dest.open("wb") as handle:
        shutil.copyfileobj(resp, handle, 8 * 1024 * 1024)


def download_public(uri: str, dest: Path, *, expected_size: int | None = None, expected_md5_b64: str | None = None) -> dict:
    """Downloads the public zip to `dest`. Reuses a complete local file of the same size; never replaces a different file."""
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    head = public_head(uri)
    verify_public_head(head)
    size = int(expected_size or head["size_bytes"])
    md5 = expected_md5_b64 or head.get("md5_b64") or None
    if dest.is_file():
        info = local_zip_info(dest)
        if info["size_bytes"] != size:
            raise convert.Incompatible(f"{dest} ya existe con {info['size_bytes']} bytes, se esperaban {size}; usar otra carpeta")
        if md5 and info["md5_b64"] != md5:
            raise convert.Incompatible(f"{dest} ya existe con otro MD5; usar otra carpeta")
        return {"status": "ya estaba", "path": str(dest), "size_bytes": info["size_bytes"], "md5_b64": info["md5_b64"], "origen": "disco"}
    partial = dest.with_name(dest.name + ".partial")
    partial.unlink(missing_ok=True)
    url = https_url(uri)
    print(f"descargando {url} hacia {dest}", flush=True)
    if not (head.get("accept_ranges_bytes") and _download_curl_parallel(url, partial, size)):
        print("descarga en un solo flujo", flush=True)
        _download_stream(url, partial)
    if not partial.is_file() or partial.stat().st_size != size:
        got = partial.stat().st_size if partial.is_file() else 0
        partial.unlink(missing_ok=True)
        raise convert.Incompatible(f"la descarga quedó incompleta: {got} bytes, se esperaban {size}")
    info = local_zip_info(partial)
    if md5 and info["md5_b64"] != md5:
        partial.unlink(missing_ok=True)
        raise convert.Incompatible(f"MD5 distinto: {info['md5_b64']} contra {md5}")
    partial.replace(dest)
    return {"status": "bajado", "path": str(dest), "size_bytes": info["size_bytes"], "md5_b64": info["md5_b64"], "origen": "https"}


def verify_upload(local_info: dict, remote: dict | None) -> dict[str, int]:
    """Verifies that the remote object exists, matches size and MD5, is non-composite and has no Content-Encoding."""
    if remote is None:
        raise convert.Incompatible("el objeto no existe en GCS")
    checks = {
        "tamaño distinto al zip local": int(remote["size_bytes"] != local_info["size_bytes"]),
        "MD5 ausente en GCS (objeto compuesto)": int(not remote.get("md5_b64")),
        "MD5 distinto del zip local": int(bool(remote.get("md5_b64")) and remote["md5_b64"] != local_info["md5_b64"]),
        "objeto compuesto (component_count presente)": int(remote.get("component_count") is not None),
        "Content-Encoding presente (rompe rangos paralelos)": int(bool(remote.get("content_encoding"))),
    }
    if any(checks.values()):
        bad = ", ".join(f"{k} ({v})" for k, v in checks.items() if v)
        raise convert.Incompatible(f"la subida a GCS no pasa la verificación: {bad}")
    return checks
