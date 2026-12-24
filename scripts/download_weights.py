"""Download the Torchreid model zoo weights into models/weights/.

Links: https://kaiyangzhou.github.io/deep-person-reid/MODEL_ZOO
"""
import hashlib
import shutil
import urllib.request
from pathlib import Path

FOLDER = Path(__file__).resolve().parent.parent / "models" / "weights"
FILES = {  # name: Google Drive id
    "osnet_x1_0_market1501.pth": "1vduhq5DpN2q1g4fYEZfPI17MJeh9qyrA",
    "osnet_x0_5_market1501.pth": "1PLB9rgqrUM7blWrg4QlprCuPT7ILYGKT",
    "osnet_x0_25_market1501.pth": "1z1UghYvOTtjx7kEoRfmqSMu-z62J6MAj",
    "osnet_x1_0_msmt17.pth": "1IosIFlLiulGIjwW3H8uMRmx3MzPwf86x",
    "osnet_x0_25_msmt17.pth": "1Kkx2zW89jq_NETu4u42CFZTMVD5Hwm6e",
}


def main():
    FOLDER.mkdir(parents=True, exist_ok=True)
    for name, file_id in FILES.items():
        target = FOLDER / name
        if not target.exists():
            url = f"https://drive.usercontent.google.com/download?id={file_id}&export=download&confirm=t"
            partial = target.with_suffix(".part")
            with urllib.request.urlopen(url, timeout=60) as reply, open(partial, "wb") as out:
                if "text/html" in reply.headers.get("Content-Type", ""):
                    raise SystemExit(f"Google Drive refused {name}. Download it by hand:\n"
                                     f"https://drive.google.com/file/d/{file_id}/view\nand save it as {target}")
                shutil.copyfileobj(reply, out)
            partial.replace(target)
        print(name, target.stat().st_size, "bytes, sha256", hashlib.sha256(target.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
