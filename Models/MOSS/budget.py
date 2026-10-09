"""Adaptive MOSS text budgeting, independent of an inference backend.

Learn from successful generations, partition only the next dispatch window,
and learn from a failed unit only after its replacement children finish.
Budgets count autoregressive
positions, not the 32 parallel codebook values at each position.
"""
from dataclasses import dataclass, field
import math
import re
from statistics import median_high


@dataclass(frozen=True)
class BudgetPolicy:
    max_new_tokens: int = 5000
    target_seconds: float = 300.0
    frames_per_second: float = 12.5
    termination_positions: int = 34
    bootstrap_positions_per_character: float = 0.75
    batch_length_ratio: float = 1.3

    def __post_init__(self):
        if self.max_new_tokens < 128 or self.target_seconds <= 0:
            raise ValueError("Invalid MOSS generation budget")
        if self.target_positions >= self.max_new_tokens:
            raise ValueError("The output target must leave room below the hard limit")

    @property
    def target_positions(self):
        return math.ceil(self.target_seconds * self.frames_per_second) + self.termination_positions

    @property
    def split_positions(self):
        return min(int(self.max_new_tokens * 0.9), math.ceil(self.target_positions * 1.2))

    def generation_limit(self, text):
        # Detect pathological repetition early on tiny inputs. Large inputs get
        # the full allocation; this never asks MOSS to alter its speaking rate.
        words = len(text.split())
        # Whitespace is not a useful word count for Chinese/Japanese text.
        cjk = len(re.findall(r"[\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af]", text))
        return min(self.max_new_tokens, max(128, 25 * max(words, cjk)))


@dataclass
class Recovery:
    characters: int
    limit: int
    pending: int = 1
    positions: int = 0


@dataclass
class TextUnit:
    order: tuple[int, ...]
    text: str
    retries: int = 0
    recovery: Recovery | None = None


def partition_text(text, count):
    """Balanced paragraph/sentence cuts retaining every input character.

    A long indivisible sentence is left intact: a caller can report that it
    cannot safely split it, rather than cutting a word or silently losing text.
    """
    count = max(2, count)
    paragraphs = [m.end() for m in re.finditer(r"\n[ \t]*\n+", text)]
    sentences = [m.end() for m in re.finditer(r"[.!?。！？][\"'”’)]*(?:\s+|(?=[\u3400-\u9fff]))", text)]
    boundaries = sorted({p for p in paragraphs + sentences if 0 < p < len(text)})
    if not boundaries:
        return [text]
    # Prefer paragraph boundaries when enough are available to balance units.
    candidates = paragraphs if len(paragraphs) >= count - 1 else boundaries
    candidates = sorted({p for p in candidates if 0 < p < len(text)})
    cuts = []
    for i in range(1, count):
        remaining = [p for p in candidates if p > (cuts[-1] if cuts else 0)]
        if not remaining:
            break
        cuts.append(min(remaining, key=lambda p: abs(p - len(text) * i / count)))
    offsets = [0, *cuts, len(text)]
    return [text[a:b] for a, b in zip(offsets, offsets[1:]) if a < b]


@dataclass
class AdaptiveBudget:
    policy: BudgetPolicy = field(default_factory=BudgetPolicy)
    observations: list[tuple[int, int, bool]] = field(default_factory=list)
    longest_safe_success: int = 0
    target_characters: int = field(init=False)
    split_characters: int = field(init=False)

    def __post_init__(self):
        ratio = self.policy.bootstrap_positions_per_character
        self.target_characters = int(self.policy.target_positions / ratio)
        self.split_characters = int(self.policy.split_positions / ratio)

    def observe(self, characters, positions, *, strong=False):
        if characters <= 0 or positions <= 0 or (positions < 1000 and not strong):
            return
        self.observations.append((characters, positions, strong))
        self.observations = self.observations[-24:]
        observations = self.observations
        if not any(s for _, _, s in observations):
            reference_minimum = min(5000, max(1000, self.policy.target_positions // 3))
            if len(observations) < 3 or max(n for _, n, _ in observations) < reference_minimum:
                return
        longest = max(c for c, _, _ in observations)
        nearby = [o for o in observations if o[0] >= longest / 2][-5:]
        if len(nearby) < 2 and not any(s for _, _, s in nearby):
            return
        ratio = median_high(n / c for c, n, _ in nearby)
        self.target_characters = max(1, int(self.policy.target_positions / ratio))
        self.split_characters = max(self.target_characters, self.longest_safe_success,
                                    int(self.policy.split_positions / ratio))


class Planner:
    def __init__(self, texts, policy=None):
        self.budget = AdaptiveBudget(policy or BudgetPolicy())
        self.pending = [TextUnit((i,), text) for i, text in enumerate(texts) if text.strip()]
        self.completed = []
        self.events = []

    def _replace(self, unit, parts):
        if len(parts) < 2:
            raise RuntimeError("MOSS unit cannot be split at a paragraph or sentence boundary")
        if "".join(parts) != unit.text:
            raise AssertionError("MOSS partition lost source text")
        if unit.recovery:
            unit.recovery.pending += len(parts) - 1
        index = next(i for i, item in enumerate(self.pending) if item is unit)
        children = [TextUnit((*unit.order, i), text, recovery=unit.recovery)
                    for i, text in enumerate(parts)]
        self.pending[index:index + 1] = children
        self.events.append(dict(event="split", order=unit.order, children=len(children)))

    def split(self, unit):
        self._replace(unit, partition_text(unit.text, 2))

    def next_batch(self, batch_size):
        if batch_size < 1:
            raise ValueError("Batch size must be positive")
        while self.pending:
            policy = self.budget.policy
            jobs = sorted(self.pending, key=lambda u: (policy.generation_limit(u.text), len(u.text), u.order))
            chosen = [jobs[0]]
            for unit in jobs[1:batch_size]:
                if (len(unit.text) > len(jobs[0].text) * policy.batch_length_ratio
                        or policy.generation_limit(unit.text) > policy.generation_limit(jobs[0].text) * policy.batch_length_ratio):
                    break
                chosen.append(unit)
            changed = False
            for unit in chosen:
                if len(unit.text) <= self.budget.split_characters:
                    continue
                count = max(2, math.ceil(len(unit.text) / self.budget.split_characters),
                            int(len(unit.text) / self.budget.target_characters + 0.5))
                self._replace(unit, partition_text(unit.text, count))
                changed = True
            if not changed:
                return chosen
        return []

    def record(self, unit, positions, completed):
        policy = self.budget.policy
        limit = policy.generation_limit(unit.text)
        if not completed:
            if limit < policy.max_new_tokens:
                unit.retries += 1
                if unit.retries > 2:
                    raise RuntimeError("MOSS repeatedly exhausted the short-input budget")
                self.events.append(dict(event="retry", order=unit.order, attempt=unit.retries))
                return
            if unit.recovery is None:
                unit.recovery = Recovery(len(unit.text), limit)
            self.split(unit)
            return
        self.pending = [item for item in self.pending if item is not unit]
        self.completed.append(unit)
        if positions < policy.split_positions:
            self.budget.longest_safe_success = max(self.budget.longest_safe_success, len(unit.text))
        recovery = unit.recovery
        if recovery is None:
            self.budget.observe(len(unit.text), positions)
        else:
            recovery.positions += positions
            recovery.pending -= 1
            if recovery.pending == 0:
                # A looping failure is not evidence that all future units need
                # to be smaller. Learn only from the completed replacement.
                if recovery.positions >= recovery.limit:
                    self.budget.observe(recovery.characters, recovery.positions, strong=True)
                self.events.append(dict(event="recovery", positions=recovery.positions,
                                        pathological=recovery.positions < recovery.limit))


def kv_cache_bytes(prompt_positions, generation_limits, *, layers=36, kv_heads=8,
                   head_dim=128, bytes_per_value=2, allocation_step=256):
    """Conservative rectangular batch allocation, including prompt and padding."""
    length = max(prompt_positions) + max(generation_limits)
    capacity = math.ceil(length / allocation_step) * allocation_step
    return len(prompt_positions) * capacity * 2 * layers * kv_heads * head_dim * bytes_per_value
