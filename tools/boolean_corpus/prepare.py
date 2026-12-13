"""Fetch only the pinned research fixtures. See docs/boolean_corpus.md for terms."""
import argparse
import hashlib
import io
from pathlib import Path
import subprocess
import tarfile
import tempfile
import zipfile

HERE = Path(__file__).resolve().parent
OUT = HERE.parents[1] / "prior_art/boolean-corpus"
CMU = "https://www.cs.cmu.edu/~kmcrane/Projects/ModelRepository/"
STANFORD = "https://graphics.stanford.edu/pub/3Dscanrep/bunny.tar.gz"
THINGI = ("https://huggingface.co/datasets/Thingi10K/Thingi10K/resolve/"
          "2d5d3b2f3cd3711028ad75b12788c13b25559ec6/raw_meshes/")
ARCHIVES = {
    "spot": ("spot/spot_triangulated.obj", "1d4082da4e940f6a4cfdf648fd77e1647ac613c618dbff933f1ba23fad254608"),
    "bob": ("bob/bob_tri.obj", "0b9a3e750ad776cf1d5721eb793cc3add31cadb79e99dbd987ce03357ac44253"),
    "blub": ("blub/blub_triangulated.obj", "0b10a303b407ef1a5ba8c406f18842cdf4e62ea411e3279232f2dbfd9bfca811"),
    "oloid": ("oloid256_tri.obj", "39e4d879848ed7d57cff16f43cde877b9f7d26170583b39286127a3bd53a86d2"),
}
# Only entries marked Creative Commons - Public Domain Dedication in input_summary.csv.
PRINTS = {
    "cable": (63769, "36aad64d723bdaa28f94f31e2e47ea3a66ad902531481355bdffbccea5cebf79"),
    "holder": (69883, "edeed68bb8ac5344396570c6f20b62d172286afdce8a07481dc7254e983de7da"),
    "roller": (69917, "620e24b26d4d7dceb9062952c00c12a6d6a778d1210ade0068bd7894a06dfaa8"),
    "gear": (70561, "84c5541dcc7a42720974e3f693689a5474d3e4462c8c4f3c5b9cc2f7c128ed18"),
    "grille": (1621241, "a8edf8157aeb5396539e7aadd6b6cea5ec76f1bb7c339c6c6239316a09bf38d5"),
    "spacer": (1716285, "59dbf4e211207d8d96791390a1205a7d4c16785edce76b48503e87c73e12aeeb"),
}


def fetch(url, sha):
    path = OUT / "sources" / url.rsplit("/", 1)[1]
    data = path.read_bytes() if path.exists() else subprocess.check_output([
        "curl", "--fail", "--silent", "--show-error", "--location", "--proto", "=https",
        "--max-time", "120", "--max-filesize", "6000000", url])
    if hashlib.sha256(data).hexdigest() != sha:
        raise ValueError(f"Unexpected SHA-256 for {path.name} from {url}")
    if not path.exists():
        path.write_bytes(data)
    return data


def off(points, faces):
    lines = ["OFF", f"{len(points)} {len(faces)} 0"]
    lines.extend(" ".join(map(str, p)) for p in points)
    for a, b, c in faces:
        lines.append(f"3 {a} {b} {c}")
    return ("\n".join(lines) + "\n").encode()


def obj(data):
    points, faces = [], []
    for line in data.decode("latin1").splitlines():
        fields = line.split()
        if fields[:1] == ["v"]:
            points.append(fields[1:4])
        if fields[:1] == ["f"]:
            faces.append([int(t.split("/")[0]) - 1 for t in fields[1:]])
    return off(points, faces)


def stl(data):
    points, ids = {}, []
    for line in data.decode("ascii").splitlines():
        fields = line.split()
        if fields[:1] == ["vertex"]:
            point = tuple(map(float, fields[1:]))
            ids.append(points.setdefault(point, len(points)))
    return off(points, [ids[i:i + 3] for i in range(0, len(ids), 3)])


def bunny():
    data = fetch(STANFORD, "a5720bd96d158df403d153381b8411a727a1d73cff2f33dc9b212d6f75455b84")
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as archive:
        lines = archive.extractfile("bunny/reconstruction/bun_zipper.ply").read().decode().splitlines()
    start = lines.index("end_header") + 1
    n = int(next(t for t in lines if t.startswith("element vertex ")).split()[2])
    return off([t.split()[:3] for t in lines[start:start + n]],
               [t.split()[1:] for t in lines[start + n:] if t.strip()])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reducer", type=Path, help="local executable built from reduce.cpp")
    parser.add_argument("--stanford-research", action="store_true",
                        help="include the Stanford Bunny under Stanford's research terms")
    args = parser.parse_args()
    reducer = args.reducer.resolve(strict=True)
    checks = {file: sha for sha, file in
              (line.split() for line in (HERE / "prepared.sha256").read_text().splitlines())}
    (OUT / "sources").mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=OUT) as tmp:
        staged = Path(tmp)

        def prepare(name, data, holes=0, target=0):
            result = subprocess.check_output([reducer, str(holes), str(target)], input=data)
            if hashlib.sha256(result).hexdigest() != checks[f"{name}.off"]:
                raise ValueError(f"{name} differs from the study. Check the CGAL version and build flags.")
            print(name, *result.decode().split()[1:3])
            (staged / f"{name}.off").write_bytes(result)

        prepare("teapot", (HERE / "utah-teapot.off").read_bytes())
        for name, (member, sha) in ARCHIVES.items():
            data = fetch(CMU + name + ".zip", sha)
            with zipfile.ZipFile(io.BytesIO(data)) as archive:
                prepare(name, obj(archive.read(member)), target=900)
        for name, (number, sha) in PRINTS.items():
            prepare(name, stl(fetch(THINGI + f"{number}.stl", sha)))
        if args.stanford_research:
            prepare("bunny", bunny(), holes=5, target=900)
        for path in staged.iterdir():
            path.replace(OUT / path.name)


if __name__ == "__main__":
    main()
