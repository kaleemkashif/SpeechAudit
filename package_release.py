from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
from build_site import build


def archive(target, files, prefix):
    with ZipFile(target, "w", ZIP_DEFLATED) as z:
        for f in files:
            z.write(f, prefix + f.as_posix())
    with ZipFile(target) as z:
        assert z.testzip() is None


if __name__ == "__main__":
    build()
    local = [
        Path(n)
        for n in [
            "README.md",
            "launch.sh",
            "enable_vad.sh",
            "benchmark.py",
            "pyproject.toml",
        ]
    ]
    local += (
        sorted(Path("speechaudit").glob("*.py"))
        + sorted(Path("speechaudit").glob("*.html"))
        + sorted(Path("tests").glob("*.py"))
    )
    archive("public/SpeechAudit-local.zip", local, "SpeechAudit/")
    public = [Path("public/index.html"), Path("public/SpeechAudit-local.zip")]
    complete = (
        local
        + public
        + [
            Path(n)
            for n in ["WEBSITE.md", "build_site.py", "browser.js", "package_release.py"]
        ]
    )
    archive("../SpeechAudit-Complete.zip", complete, "SpeechAudit/")
    with ZipFile("../SpeechAudit-Website.zip", "w", ZIP_DEFLATED) as z:
        for f in public:
            z.write(f, f.name)
