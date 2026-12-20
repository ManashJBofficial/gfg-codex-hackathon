"""Prepare the executable icon, version metadata and offline API documentation."""
import argparse
import json
from pathlib import Path
import tarfile

from PIL import Image, ImageDraw


def icon(path):
    # Render the project mark (askyourfootage-mark.svg) at high resolution.
    scale = 16
    size = 64 * scale
    image = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(image)
    mark = "#5ECF94"
    stroke = round(4.5 * scale)

    def point(x, y):
        return round(x * scale), round(y * scale)

    def bracket(*points):
        scaled = [point(x, y) for x, y in points]
        draw.line(scaled, fill=mark, width=stroke, joint="curve")
        radius = stroke / 2
        for x, y in scaled:
            draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=mark)

    bracket((4, 16), (4, 4), (16, 4))
    bracket((48, 4), (60, 4), (60, 16))
    bracket((60, 48), (60, 60), (48, 60))
    bracket((16, 60), (4, 60), (4, 48))
    draw.polygon([point(25, 20), point(25, 44), point(45, 32)], fill=mark)
    image.save(path, sizes=[(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)])


def version_metadata(path, version):
    numbers = tuple(int(value) for value in version.split(".")) + (0,)
    path.write_text(f"""VSVersionInfo(
    ffi=FixedFileInfo(filevers={numbers}, prodvers={numbers}, mask=0x3f,
        flags=0x0, OS=0x40004, fileType=0x1, subtype=0x0, date=(0, 0)),
    kids=[StringFileInfo([StringTable('040904B0', [
        StringStruct('FileDescription', 'AskYourFootage'),
        StringStruct('FileVersion', '{version}'),
        StringStruct('InternalName', 'AskYourFootage'),
        StringStruct('OriginalFilename', 'AskYourFootage.exe'),
        StringStruct('ProductName', 'AskYourFootage'),
        StringStruct('ProductVersion', '{version}')])]),
        VarFileInfo([VarStruct('Translation', [1033, 1200])])])
""", encoding="utf-8")


def documentation_assets(inputs):
    destination = inputs / "api-docs"
    destination.mkdir(exist_ok=True)
    archives = {
        "swagger-ui-dist-5.36.0.tgz": {
            "package/swagger-ui-bundle.js": "swagger-ui-bundle.js",
            "package/swagger-ui.css": "swagger-ui.css",
            "package/LICENSE": "SWAGGER-LICENSE.txt",
            "package/NOTICE": "SWAGGER-NOTICE.txt",
            "package/swagger-ui-bundle.js.LICENSE.txt": "swagger-ui-bundle.js.LICENSE.txt",
        },
        "redoc-3.4.1.tgz": {
            "package/bundles/redoc.standalone.js": "redoc.standalone.js",
            "package/LICENSE": "REDOC-LICENSE.txt",
        },
    }
    for archive, files in archives.items():
        with tarfile.open(inputs / archive, "r:gz") as source:
            for member, name in files.items():
                with source.extractfile(member) as stream:
                    (destination / name).write_bytes(stream.read())


def frontend_notices(inputs):
    frontend = Path(__file__).resolve().parents[2] / "frontend"
    lock = json.loads((frontend / "package-lock.json").read_text(encoding="utf-8"))
    notices = []
    for relative, package in sorted(lock["packages"].items()):
        if not relative.startswith("node_modules/") or package.get("dev"):
            continue
        directory = (frontend / relative).resolve()
        if not directory.is_relative_to(frontend / "node_modules") or not directory.is_dir():
            continue
        notices.append(f"\n{relative} {package.get('version', '')} ({package.get('license', 'see package license')})\n")
        for file in sorted(directory.iterdir()):
            if file.is_file() and file.name.upper().startswith(("LICENSE", "LICENCE", "NOTICE", "COPYING")):
                notices.append(file.read_text(encoding="utf-8", errors="replace"))
    (inputs / "FRONTEND-LICENSES.txt").write_text("\n".join(notices), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--version", required=True)
    args = parser.parse_args()
    icon(args.inputs / "app.ico")
    version_metadata(args.inputs / "version.txt", args.version)
    documentation_assets(args.inputs)
    frontend_notices(args.inputs)


if __name__ == "__main__":
    main()
