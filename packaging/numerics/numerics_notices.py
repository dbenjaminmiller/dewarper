from pathlib import Path
import json

ROOT = Path(__file__).resolve().parent
MANIFEST = json.loads((ROOT / "manifest.json").read_text())
LICENSES = {
    "ceres": ["LICENSE"],
    "eigen": ["COPYRIGHT-NOTICES", "COPYING.APACHE", "COPYING.BSD", "COPYING.MINPACK",
              "COPYING.MPL2", "COPYING.README", "LICENSE"],
}
NAMES = {"ceres": "Ceres Solver", "eigen": "Eigen"}
COMPONENTS = {"ceres": "ceres-solver", "eigen": "eigen"}


def windows_components():
    return [(f"{NAMES[key]} {MANIFEST['dependencies'][key]['version']} (Dewarper numerical patches)",
             ROOT / "notices" / key, LICENSES[key], []) for key in ("ceres", "eigen")]


def sections():
    result = {}
    for key in ("ceres", "eigen"):
        name = COMPONENTS[key]
        version = MANIFEST["dependencies"][key]["version"]
        texts = [(ROOT / "notices" / key / filename).read_text().strip()
                 for filename in LICENSES[key]]
        result[name] = (f"{name}\n{'=' * len(name)}\n\n{NAMES[key]} {version}; "
                        "Dewarper's pinned numerical backend with local arithmetic patches.\n\n"
                        + "\n\n".join(texts))
    return result
