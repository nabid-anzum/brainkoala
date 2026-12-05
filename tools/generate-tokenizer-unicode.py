import json
import pathlib
import random

import tokenizers

from tokenizers import Regex, Tokenizer
from tokenizers.pre_tokenizers import Digits, Split

if tokenizers.__version__ != "0.23.3":
    raise RuntimeError("Unexpected tokenizer reference version.")

out = pathlib.Path("/out")
flags = bytearray(0x110000)

# These are Unicode classification data, not a
# production dependency or inference implementation.
# Obtain exact classifications from the pinned
# development reference environment.

properties = [
    (r"\p{L}+", 1, "Aé中", "Aé中"),
    (r"\p{N}+", 2, "1²Ⅲ", "1²Ⅲ"),
    (r"\s+", 4, " \t\n", " \t\n")
]

splitters = []

for pattern, bit, sample, expected in properties:

    splitter = Split(
        Regex(pattern),
        behavior="removed",
        invert=True
    )

    actual = "".join(
        part
        for part, _ in splitter.pre_tokenize_str(sample + "!")
    )

    if actual != expected:
        raise RuntimeError(
            f"Unicode property probe mismatch: {pattern}"
        )

    splitters.append((splitter, bit))

digits = Digits(individual_digits=True)

smoke = digits.pre_tokenize_str("A1A²A")

if [part for part, _ in smoke] != ["A","1","A","²","A"]:
    raise RuntimeError("Unexpected numeric splitting behavior.")

print("Unicode classification probes: PASSED", flush=True)

for start in range(0, 0x110000, 2048):

    chars = [
        chr(cp)
        for cp in range(
            start, min(start + 2048, 0x110000)
        )
        if not 0xD800 <= cp <= 0xDFFF
    ]

    text = "".join(chars)

    if not text:
        continue

    for splitter, bit in splitters:

        for piece, _ in splitter.pre_tokenize_str(text):

            for ch in piece:
                flags[ord(ch)] |= bit

    # A nonnumeric separator guarantees that isolated
    # numeric characters can be distinguished from
    # singleton ordinary-text chunks.

    separated = "A" + "A".join(chars) + "A"

    for piece, _ in digits.pre_tokenize_str(separated):

        if len(piece) == 1 and piece != "A":
            flags[ord(piece)] |= 8

    if start % 131072 == 0:
        print(
            f"Unicode scalars processed through U+{start:06X}",
            flush=True
        )

assert flags[ord("A")] == 1
assert flags[ord("5")] == 10
assert flags[ord(" ")] == 4
assert flags[ord("!")] == 0

ranges = []

i = 0

while i < len(flags):

    if flags[i] == 0:
        i += 1
        continue

    j = i + 1

    while j < len(flags) and flags[j] == flags[i]:
        j += 1

    ranges.append((i, j - 1, flags[i]))
    i = j

header = [
    "// Generated Unicode classification data.",
    "// Reference: Hugging Face tokenizers 0.23.3.",
    "// Bits: letter=1, number=2, whitespace=4, numeric=8.",
    "static constexpr UnicodeRange unicode_ranges[] = {"
]

for first, last, flag in ranges:
    header.append(
        f"    {{0x{first:X}U, 0x{last:X}U, {flag}U}},"
    )

header.append("};")

(out / "tokenizer_unicode.inc").write_text(
    "\n".join(header) + "\n"
)

print("Unicode property ranges:", len(ranges))

# Independently create additional tokenizer fixtures.
# Include randomized Unicode and mixed-script inputs.

reference = Tokenizer.from_file("/assets/tokenizer.json")

rng = random.Random(1802)

alphabet = list(
    "abcdefghijklmnopqrstuvwxyz"
    "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    "0123456789"
    " !?.,-'\"\t\r\n"
    "বাংলা日本語中文العربية"
    "é²Ⅲ"
) + [
    "\u0301", "\u200b", "\u200d",
    "\u00a0", "\u2003", "\x00",
    "🐨", "🌍", "👩", "💻"
]

fixtures = []

for index in range(300):

    if index < 200:

        text = "".join(
            rng.choice(alphabet)
            for _ in range(rng.randrange(1, 100))
        )

    else:

        scalars = []

        while len(scalars) < rng.randrange(8, 30):

            cp = rng.randrange(0x110000)

            if not 0xD800 <= cp <= 0xDFFF:
                scalars.append(chr(cp))

        text = "".join(scalars)

    ids = reference.encode(
        text, add_special_tokens=False
    ).ids

    fixtures.append({
        "text": text,
        "ids": ids,
        "decoded_all": reference.decode(
            ids, skip_special_tokens=False
        ),
        "decoded_without_special": reference.decode(
            ids, skip_special_tokens=True
        )
    })

(out / "additional-fixtures.json").write_text(
    json.dumps(fixtures, ensure_ascii=True, indent=2) + "\n"
)

print("Additional randomized fixtures:", len(fixtures))
print("UNICODE DATA AND REFERENCE FIXTURES: PASSED")
