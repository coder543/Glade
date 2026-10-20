"""Read callable IP voice IDs from the pinned upstream cookbook."""

import re
from pathlib import Path


def builtin_voices(source: Path):
    text = (source / "cookbooks" / "instruction_en.md").read_text()
    plain = text.split("### Chinese voices without emotion variants\n", 1)[1].split("\n### ", 1)[0]
    emotional = text.split("### Chinese voices with emotion variants\n", 1)[1].split("\n### ", 1)[0]
    english = text.split("### English voices **new**\n", 1)[1].split("\n## ", 1)[0]

    def rows(section):
        for line in section.splitlines():
            if not line.startswith("|"):
                continue
            fields = [field.strip() for field in line.split("|")[1:-1]]
            if fields[0] in ("ip", "Base voice") or fields[0].startswith(":---"):
                continue
            yield fields

    result = [dict(id=row[0], language="zh") for row in rows(plain)]
    for row in rows(emotional):
        # The base name is descriptive, not a callable ID. Only each explicitly
        # documented emotion variant belongs in the runtime voice inventory.
        result.extend(dict(id=name, language="zh") for name in re.findall(r"`([^`]+)`", row[-1]))
    result.extend(dict(id=row[0], language="en") for row in rows(english))
    if len({row["id"] for row in result}) != len(result):
        raise ValueError("Upstream voice inventory contains duplicate callable IDs")
    if not result or not any(row["id"] == "US_Stella" for row in result):
        raise ValueError("Upstream voice cookbook does not match the pinned inventory")
    return result
