"""Download + ekstrak dataset ke data/<nama>/ (folder data/ ada di .gitignore).

Pakai:  python scripts/download_data.py mhealth uci pamap2 dsads recgym   (atau: all)
Colab:  !python scripts/download_data.py all --root /content/data
Zip yang sudah ada di <root>/_zips dipakai ulang (resume sederhana: hapus file zip yang rusak lalu ulangi).
"""
import argparse
import shutil
import urllib.request
import zipfile
from pathlib import Path

UCI = "https://archive.ics.uci.edu/static/public"
URLS = {
    "mhealth": f"{UCI}/319/mhealth+dataset.zip",
    "uci": f"{UCI}/240/human+activity+recognition+using+smartphones.zip",   # berisi zip bersarang
    "pamap2": f"{UCI}/231/pamap2+physical+activity+monitoring.zip",          # berisi zip bersarang (~690 MB)
    "dsads": f"{UCI}/256/daily+and+sports+activities.zip",
    # RecGym: UCI #1128 (slug pakai ':' dan akhiran '-7')
    "dg": f"{UCI}/245/daphnet+freezing+of+gait.zip",
    "hapt": f"{UCI}/341/smartphone+based+recognition+of+human+activities+and+postural+transitions.zip",
    "oppo": f"{UCI}/226/opportunity+activity+recognition.zip",
    # Tidak ada URL otomatis (unduh manual ke data/<nama>/, lihat README): uschad, skodar, wisdm, rw, motionsense, sho
    "recgym": f"{UCI}/1128/recgym:+gym+workouts+recognition+dataset+with+imu+and+capacitive+sensor-7.zip",
}


def download(url, dst):
    if dst.exists() and zipfile.is_zipfile(dst):
        print(f"  zip sudah ada: {dst}")
        return
    print(f"  download {url}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(url, timeout=60) as r, open(dst, "wb") as f:
        while chunk := r.read(1 << 20):
            f.write(chunk)
    if not zipfile.is_zipfile(dst):
        dst.unlink()
        raise RuntimeError(f"file bukan zip valid (URL salah / koneksi putus): {url}")


def extract(zip_path, out):
    out.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(out)  # zipfile membuang '..' dan path absolut
    # UCI-HAR & PAMAP2 membungkus zip di dalam zip: ekstrak lalu hapus zip dalamnya
    while inner := list(out.rglob("*.zip")):
        for p in inner:
            with zipfile.ZipFile(p) as z:
                z.extractall(out)
            p.unlink()
    shutil.rmtree(out / "__MACOSX", ignore_errors=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("datasets", nargs="+", help="mhealth uci pamap2 dsads recgym dg hapt oppo | all")
    ap.add_argument("--root", default="data")
    args = ap.parse_args()
    names = list(URLS) if "all" in args.datasets else args.datasets
    root = Path(args.root)
    for n in names:
        print(f"[{n}]")
        out = root / n
        if out.exists() and any(out.iterdir()):
            print("  sudah terekstrak, lewati")
            continue
        download(URLS[n], root / "_zips" / f"{n}.zip")
        extract(root / "_zips" / f"{n}.zip", out)
    print("selesai")


if __name__ == "__main__":
    main()
