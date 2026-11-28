import re


_START = re.compile(r"\b(?:ingredients?(?:\s+list)?|inci)\b", re.IGNORECASE)
_END = re.compile(
    r"\b(?:directions|how to use|usage|warnings?|cautions?|storage|"
    r"manufactured by|distributed by|made in|net contents)\b",
    re.IGNORECASE,
)


def is_ingredient_heading(line):
    return _START.search(str(line)) is not None


def is_section_end(line):
    return _END.search(str(line)) is not None


def extract_ingredient_section(lines):
    """Return only OCR lines between an ingredient heading and the next label section."""
    lines = [str(line).strip() for line in lines if str(line).strip()]
    for index, line in enumerate(lines):
        start = _START.search(line)
        if not start:
            continue

        section = []
        first_line = line[start.end():].strip(" \t:.-")
        if first_line:
            section.append(first_line)

        for following in lines[index + 1:]:
            end = _END.search(following)
            if end:
                before_end = following[:end.start()].strip(" \t:.-")
                if before_end:
                    section.append(before_end)
                break
            section.append(following)
        return ", ".join(section)
    return ""
