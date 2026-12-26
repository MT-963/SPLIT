"""Download ASVspoof 5 from Zenodo (doi 10.5281/zenodo.14498691, ODC-By 1.0), verify MD5 and unpack.

  python scripts/get_asvspoof5.py --out /data/asvspoof5 --parts protocols     # 21 MB: enough for `splitlib split`
  python scripts/get_asvspoof5.py --out /data/asvspoof5                       # protocols + train + dev, 58 GB
  python scripts/get_asvspoof5.py --out /data/asvspoof5 --parts eval          # 85 GB, only for the final evaluation

Run the same command again after an interruption: it continues where it stopped. Each archive is deleted
once it is unpacked; --keep-archives keeps it (twice the disk space).
"""
import argparse
import hashlib
import shutil
import sys
import tarfile
import urllib.error
import urllib.request
from pathlib import Path

URL = "https://zenodo.org/records/14498691/files/{}?download=1"
# part -> (folder made by unpacking, .flac files in it, GB, {archive: md5}); counts and MD5 from the Zenodo record
PARTS = {
    "protocols": ("ASVspoof5_protocols", 0, 0.03, {"ASVspoof5_protocols.tar.gz": "865d0e894ea9f686f0f37e5ae3ae3616"}),
    "train": ("flac_T", 182357, 37.5, {
        "flac_T_aa.tar": "b0cc86b14826a7701b52aad4f53daf9c", "flac_T_ab.tar": "d05be3f4be7a343fdbdd0ed29fdff2e1",
        "flac_T_ac.tar": "70d1ba4ad75a20aef3dae541fbd321e3", "flac_T_ad.tar": "c9bb56af2cc410d98338d74babcb95c9",
        "flac_T_ae.tar": "a3969816982f3e52300d6147ad796df7"}),
    "dev": ("flac_D", 142134, 20.0, {
        "flac_D_aa.tar": "df0be44957623991028cce59792beb17", "flac_D_ab.tar": "1e8cd685d89b64502692f1bcf1a13db3",
        "flac_D_ac.tar": "5e0031f08c30e4bdbf0c59f91b2d662b"}),
    "eval": ("flac_E_eval", 681872, 85.0, {
        "flac_E_aa.tar": "a8c800766f3d4ef87971e2b4f29663e2", "flac_E_ab.tar": "c35064188f54f07c87aba58de22534a0",
        "flac_E_ac.tar": "ed7cbcd1b2847998b72472ddf6b445e3", "flac_E_ad.tar": "626a080e994b05df49c577d7b3dede8d",
        "flac_E_ae.tar": "05f19a5e64fa556714ae1b38eb2ea70b", "flac_E_af.tar": "2ca2f52a3bbf827f7ec155ecb47e85d6",
        "flac_E_ag.tar": "671200b5de2fc1e74a563b07b057af8f", "flac_E_ah.tar": "eaf885b1299a61eb07f71e82e96dba37",
        "flac_E_ai.tar": "b2625683bf440abae2af901a45542ad9", "flac_E_aj.tar": "c50281c8233af6f3b0899604d21ade44"}),
}
CHUNK = 1 << 20


def _receive(response, part: Path, have: int, name: str) -> None:
    with response as r:
        if have and r.status != 206:                       # the server ignored the range: start again
            have = 0
        total, done, shown = have + int(r.headers.get("Content-Length") or 0), have, have
        with open(part, "ab" if have else "wb") as fh:
            while block := r.read(CHUNK):
                fh.write(block)
                done += len(block)
                if done - shown >= 512 * CHUNK:
                    shown = done
                    print(f"  {name}: {done / 1e9:.1f} of {total / 1e9:.1f} GB", flush=True)
    if done < total:
        raise SystemExit(f"{name}: connection closed after {done} of {total} bytes; run the command again")


def download(url: str, path: Path, md5: str) -> None:
    """Fetch `url` to `path`, continuing `path.part`. The file gets its final name only if the MD5 matches."""
    part = path.with_name(path.name + ".part")
    have = part.stat().st_size if part.exists() else 0
    request = urllib.request.Request(url, headers={"Range": f"bytes={have}-"} if have else {})
    try:
        _receive(urllib.request.urlopen(request, timeout=60), part, have, path.name)
    except urllib.error.HTTPError as e:
        if e.code != 416 or not have:                      # 416: already complete, only the check is missing
            raise
    h = hashlib.md5()
    with open(part, "rb") as fh:
        while block := fh.read(CHUNK):
            h.update(block)
    if h.hexdigest() != md5:
        part.unlink()
        raise SystemExit(f"{path.name}: MD5 is {h.hexdigest()}, expected {md5}; the bad download was removed")
    part.replace(path)


def fetch(part: str, out: Path, keep: bool, url: str = URL) -> Path:
    folder, n_flac, _, archives = PARTS[part]
    state = out / ".unpacked"
    state.mkdir(parents=True, exist_ok=True)
    for name, md5 in archives.items():
        if (state / name).exists():
            continue
        archive = out / name
        if not archive.exists():
            print(f"downloading {name}", flush=True)
            download(url.format(name), archive, md5)
        print(f"unpacking {name}", flush=True)
        with tarfile.open(archive) as tar:
            tar.extractall(out, filter="data")
        (state / name).touch()
        if not keep:
            archive.unlink()
    if n_flac:
        found = sum(1 for _ in (out / folder).glob("*.flac"))
        if found != n_flac:
            raise SystemExit(f"{out / folder}: {found} .flac files, expected {n_flac}")
        print(f"{out / folder}: {found} .flac files, complete")
    return out / folder


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--parts", default="protocols,train,dev", help="comma list of " + ", ".join(PARTS))
    ap.add_argument("--keep-archives", action="store_true")
    a = ap.parse_args()
    parts = a.parts.split(",")
    if unknown := set(parts) - set(PARTS):
        ap.error(f"unknown part(s) {sorted(unknown)}")
    a.out.mkdir(parents=True, exist_ok=True)
    todo = [p for p in parts if not all((a.out / ".unpacked" / n).exists() for n in PARTS[p][3])]
    need = sum(PARTS[p][2] for p in todo) * (2 if a.keep_archives else 1) + (9 if set(todo) - {"protocols"} else 0)
    free = shutil.disk_usage(a.out).free / 1e9
    if free < need:
        raise SystemExit(f"{a.out}: about {need:.0f} GB are needed, {free:.0f} GB are free")
    for part in parts:
        fetch(part, a.out, a.keep_archives)
    print("\nPut these paths into configs/local.yaml:")
    for tsv in sorted(a.out.rglob("ASVspoof5.*.tsv")):
        if tsv.name in ("ASVspoof5.train.tsv", "ASVspoof5.dev.track_1.tsv", "ASVspoof5.eval.track_1.tsv"):
            print(f"  protocols.{tsv.name.split('.')[1]}: {tsv.resolve().as_posix()}")
    for split in ("train", "dev", "eval"):
        if (a.out / PARTS[split][0]).is_dir():
            print(f"  audio_roots.{split}: {(a.out / PARTS[split][0]).resolve().as_posix()}")


if __name__ == "__main__":
    sys.exit(main())
