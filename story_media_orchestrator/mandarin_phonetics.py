"""Offline Mandarin syllable alignment, homophone deduplication, and pronunciation error detection."""
from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Any

from ._pinyin_table import load_mandarin_syllable_table

_INITIALS: tuple[str, ...] = (
    "zh", "ch", "sh",
    "b", "p", "m", "f", "d", "t", "n", "l",
    "g", "k", "h", "j", "q", "x", "r", "z", "c", "s", "y", "w",
)

_FUZZY_INITIAL_GROUPS: tuple[frozenset[str], ...] = (
    frozenset({"z", "zh"}),
    frozenset({"c", "ch"}),
    frozenset({"s", "sh"}),
    frozenset({"n", "l"}),
    frozenset({"f", "h"}),
)
_GLIDE_ONSETS: frozenset[str] = frozenset({"", "y", "w"})
_FUZZY_FINAL_GROUPS: tuple[frozenset[str], ...] = (
    frozenset({"in", "ing"}),
    frozenset({"en", "eng"}),
    frozenset({"an", "ang"}),
    frozenset({"ian", "iang"}),
    frozenset({"uan", "uang"}),
)

# High-misread words and polyphone traps in literary / xianxia dialogue.
HIGH_RISK_TTS_WORDS: tuple[tuple[str, str], ...] = (
    ("蝼蚁", "lóu yǐ（极易误读为 lóu qǐ，配音/合成后须核验音节）"),
    ("险隘", "xiǎn ài（'隘' 易误读为 yì）"),
    ("把隘", "bǎ ài（'隘' 易误读为 yì）"),
    ("重创", "zhòng chuāng（多音字，易误读为 chóng chuàng）"),
    ("血食", "xuè shí（易连读或误识为雪石）"),
    ("符露", "fú lù（专有名词，易被生僻词误读）"),
    ("着", "zhe/zháo/zhuó/zhāo（多音字）"),
    ("行", "xíng/háng（多音字）"),
    ("藏", "cáng/zàng（多音字）"),
)


def to_simplified(text: str) -> str:
    """Convert Traditional Chinese characters to Simplified Chinese when `zhconv` is available."""
    clean = str(text or "").strip()
    if not clean:
        return ""
    try:
        import zhconv

        return str(zhconv.convert(clean, "zh-cn"))
    except Exception:
        return clean


_CN_DIGITS = "零一二三四五六七八九"


def _int_to_mandarin_spoken(val: int) -> str:
    """Convert non-negative integer 0..9999 into standard spoken Mandarin numerals."""
    if val < 10:
        return _CN_DIGITS[val]
    if val < 20:
        return "十" + ("" if val == 10 else _CN_DIGITS[val % 10])
    if val < 100:
        tens, ones = divmod(val, 10)
        return _CN_DIGITS[tens] + "十" + ("" if ones == 0 else _CN_DIGITS[ones])
    units = ((1000, "千"), (100, "百"), (10, "十"), (1, ""))
    parts: list[str] = []
    rem = val
    zero_pending = False
    for divisor, label in units:
        digit, rem = divmod(rem, divisor)
        if digit == 0:
            if parts:
                zero_pending = True
        else:
            if zero_pending:
                parts.append("零")
                zero_pending = False
            parts.append(_CN_DIGITS[digit] + label)
    return "".join(parts)


def _arabic_digits_to_mandarin(text: str) -> str:
    """Replace standalone Arabic integers with spoken Mandarin numerals so ASR '12'/'17' matches '十二'/'十七'."""
    def _repl(match: re.Match[str]) -> str:
        raw = match.group(0)
        if len(raw) > 4 or (len(raw) > 1 and raw.startswith("0")):
            return "".join(_CN_DIGITS[int(ch)] for ch in raw)
        return _int_to_mandarin_spoken(int(raw))

    return re.sub(r"\d+", _repl, text)


def normalize_mandarin_text(text: str) -> str:
    """Simplify, convert Arabic integers to spoken Mandarin numerals, and strip punctuation/whitespace."""
    simplified = _arabic_digits_to_mandarin(to_simplified(text))
    return re.sub(r"[^\u4e00-\u9fffA-Za-z0-9]", "", simplified)


def char_syllables(ch: str) -> tuple[str, ...]:
    """Return tuple of toneless Mandarin syllables for a single CJK char, or empty tuple."""
    if not ch:
        return ()
    table = load_mandarin_syllable_table()
    if ch in table:
        return table[ch]
    if ch.isascii() and ch.isalnum():
        return (ch.lower(),)
    return ()


def split_pinyin_syllable(syl: str) -> tuple[str, str]:
    """Split a toneless Mandarin pinyin syllable into `(initial, final)`."""
    s = (syl or "").strip().lower()
    for ini in _INITIALS:
        if s.startswith(ini):
            return ini, s[len(ini) :]
    return "", s


def _fuzzy_initial_match(a: str, b: str) -> bool:
    if a == b:
        return True
    return any(a in grp and b in grp for grp in _FUZZY_INITIAL_GROUPS)


def _fuzzy_final_match(a: str, b: str) -> bool:
    if a == b:
        return True
    return any(a in grp and b in grp for grp in _FUZZY_FINAL_GROUPS)


def _is_hard_onset_conflict(i1: str, i2: str) -> bool:
    """Return True when two onset initials represent a genuine consonant conflict (not glide/fuzzy)."""
    if i1 == i2:
        return False
    if i1 in _GLIDE_ONSETS and i2 in _GLIDE_ONSETS:
        return False
    if _fuzzy_initial_match(i1, i2):
        return False
    return True


def _pair_phonetic_cost(c1: str, c2: str) -> tuple[float, str, bool]:
    """Compute substitution cost `(cost, kind, onset_conflict)` between two normalized chars."""
    if c1 == c2:
        return 0.0, "exact", False
    s1 = char_syllables(c1)
    s2 = char_syllables(c2)
    if not s1 or not s2:
        return 1.0, "hard_mismatch", True
    if set(s1) & set(s2):
        return 0.0, "homophone", False

    best_near_cost: float | None = None
    has_non_onset_pair = False
    for x in s1:
        i1, f1 = split_pinyin_syllable(x)
        for y in s2:
            i2, f2 = split_pinyin_syllable(y)
            if _fuzzy_initial_match(i1, i2) and _fuzzy_final_match(f1, f2):
                best_near_cost = 0.25 if best_near_cost is None else min(best_near_cost, 0.25)
            elif i1 == i2 and i1 != "" and (
                (f1 == "in" and f2 == "i")
                or (f2 == "in" and f1 == "i")
                or (f1 == "en" and f2 == "e")
                or (f2 == "en" and f1 == "e")
            ):
                best_near_cost = 0.35 if best_near_cost is None else min(best_near_cost, 0.35)
            if not _is_hard_onset_conflict(i1, i2):
                has_non_onset_pair = True

    if best_near_cost is not None:
        return best_near_cost, "near_homophone", False
    return 1.0, "hard_mismatch", (not has_non_onset_pair)


@dataclass(frozen=True)
class PronunciationReport:
    """Structured phonological comparison between expected line and ASR transcript."""

    expected_norm: str
    hypothesis_norm: str
    phonetic_cer: float
    hard_mismatches: list[dict[str, Any]] = field(default_factory=list)
    near_mismatches: list[dict[str, Any]] = field(default_factory=list)
    deletions: list[str] = field(default_factory=list)
    insertions: list[str] = field(default_factory=list)
    severe_pronunciation_error: bool = False
    summary: str = ""

    @property
    def homophone_only(self) -> bool:
        return (
            self.phonetic_cer == 0.0
            and not self.hard_mismatches
            and not self.near_mismatches
            and not self.deletions
            and not self.insertions
        )

    @property
    def onset_conflict_count(self) -> int:
        return sum(1 for item in self.hard_mismatches if item.get("onset_conflict"))

    def to_dict(self) -> dict[str, Any]:
        return {
            "expected_norm": self.expected_norm,
            "hypothesis_norm": self.hypothesis_norm,
            "phonetic_cer": self.phonetic_cer,
            "homophone_only": self.homophone_only,
            "hard_mismatches": list(self.hard_mismatches),
            "near_mismatches": list(self.near_mismatches),
            "deletions": list(self.deletions),
            "insertions": list(self.insertions),
            "onset_conflict_count": self.onset_conflict_count,
            "severe_pronunciation_error": self.severe_pronunciation_error,
            "summary": self.summary,
        }


def compare_mandarin_pronunciation(
    expected: str,
    hypothesis: str,
    *,
    phonetic_fail_threshold: float = 0.25,
) -> PronunciationReport:
    """Align expected dialogue and ASR hypothesis on Mandarin syllables to separate real misreads from homophones."""
    norm_exp = normalize_mandarin_text(expected)
    norm_hyp = normalize_mandarin_text(hypothesis)
    if not norm_exp:
        pcer = 0.0 if not norm_hyp else 1.0
        return PronunciationReport(
            expected_norm="",
            hypothesis_norm=norm_hyp,
            phonetic_cer=pcer,
            insertions=list(norm_hyp),
            severe_pronunciation_error=False,
            summary="empty_expected",
        )
    if not norm_hyp:
        return PronunciationReport(
            expected_norm=norm_exp,
            hypothesis_norm="",
            phonetic_cer=1.0,
            deletions=list(norm_exp),
            severe_pronunciation_error=True,
            summary="empty_hypothesis",
        )

    n, m = len(norm_exp), len(norm_hyp)
    dp: list[list[float]] = [[0.0] * (m + 1) for _ in range(n + 1)]
    bt: list[list[tuple[str, int | None, int | None, bool]]] = [
        [("", None, None, False)] * (m + 1) for _ in range(n + 1)
    ]
    for i in range(1, n + 1):
        dp[i][0] = float(i)
        bt[i][0] = ("del", i - 1, None, False)
    for j in range(1, m + 1):
        dp[0][j] = float(j)
        bt[0][j] = ("ins", None, j - 1, False)

    for i in range(1, n + 1):
        c1 = norm_exp[i - 1]
        for j in range(1, m + 1):
            c2 = norm_hyp[j - 1]
            sub_cost, kind, onset_conflict = _pair_phonetic_cost(c1, c2)
            options = (
                (dp[i - 1][j - 1] + sub_cost, (kind, i - 1, j - 1, onset_conflict)),
                (dp[i - 1][j] + 1.0, ("del", i - 1, None, False)),
                (dp[i][j - 1] + 1.0, ("ins", None, j - 1, False)),
            )
            best_cost, best_meta = min(options, key=lambda x: x[0])
            dp[i][j] = best_cost
            bt[i][j] = best_meta

    ops: list[tuple[str, int | None, int | None, bool]] = []
    i, j = n, m
    while i > 0 or j > 0:
        op, ii, jj, oc = bt[i][j]
        ops.append((op, ii, jj, oc))
        if op in {"exact", "homophone", "near_homophone", "hard_mismatch"}:
            i -= 1
            j -= 1
        elif op == "del":
            i -= 1
        else:
            j -= 1
    ops.reverse()

    hard_mismatches: list[dict[str, Any]] = []
    near_mismatches: list[dict[str, Any]] = []
    deletions: list[str] = []
    insertions: list[str] = []

    for op, ii, jj, oc in ops:
        if op == "hard_mismatch" and ii is not None and jj is not None:
            ec, hc = norm_exp[ii], norm_hyp[jj]
            hard_mismatches.append(
                {
                    "index": ii,
                    "expected": ec,
                    "got": hc,
                    "expected_pinyin": list(char_syllables(ec)),
                    "got_pinyin": list(char_syllables(hc)),
                    "onset_conflict": oc,
                }
            )
        elif op == "near_homophone" and ii is not None and jj is not None:
            ec, hc = norm_exp[ii], norm_hyp[jj]
            near_mismatches.append(
                {
                    "index": ii,
                    "expected": ec,
                    "got": hc,
                    "expected_pinyin": list(char_syllables(ec)),
                    "got_pinyin": list(char_syllables(hc)),
                }
            )
        elif op == "del" and ii is not None:
            deletions.append(norm_exp[ii])
        elif op == "ins" and jj is not None:
            insertions.append(norm_hyp[jj])

    pcer = round(dp[n][m] / float(n), 4)
    onset_conflicts = [h for h in hard_mismatches if h.get("onset_conflict")]
    severe = bool(
        pcer > float(phonetic_fail_threshold)
        or (len(onset_conflicts) >= 1 and n >= 4)
        or len(hard_mismatches) >= 2
        or len(deletions) >= 3
    )

    parts: list[str] = []
    if hard_mismatches:
        pairs = ", ".join(
            f"{h['expected']}({'/'.join(h['expected_pinyin'])})->{h['got']}({'/'.join(h['got_pinyin'])})"
            for h in hard_mismatches[:4]
        )
        parts.append(f"错读字音: {pairs}")
    if deletions:
        parts.append(f"漏词: {''.join(deletions[:6])}")
    if insertions:
        parts.append(f"多字: {''.join(insertions[:6])}")
    if not parts and near_mismatches:
        parts.append("仅平翘舌/前后鼻音轻微ASR近音差")
    if not parts:
        parts.append("音节完全一致" if norm_exp != norm_hyp else "逐字匹配")

    return PronunciationReport(
        expected_norm=norm_exp,
        hypothesis_norm=norm_hyp,
        phonetic_cer=pcer,
        hard_mismatches=hard_mismatches,
        near_mismatches=near_mismatches,
        deletions=deletions,
        insertions=insertions,
        severe_pronunciation_error=severe,
        summary="; ".join(parts),
    )


def scan_tts_pronunciation_risks(text: str) -> list[dict[str, str]]:
    """Identify literary/polyphone words in dialogue that warrant stem pronunciation checks."""
    clean = str(text or "").strip()
    if not clean:
        return []
    hits: list[dict[str, str]] = []
    for token, note in HIGH_RISK_TTS_WORDS:
        if token in clean:
            hits.append({"token": token, "note": note})
    return hits
