"""Reuse exact sampled IDs in a text-only byte-level BPE prompt before sampling again."""

from __future__ import annotations

from typing import TYPE_CHECKING

from tokenizers import Tokenizer, decoders, models, pre_tokenizers

if TYPE_CHECKING:
    from collections.abc import Iterator


_BYTE_ALPHABET = frozenset(pre_tokenizers.ByteLevel.alphabet())


def _pieces(ids: list[int], backend: Tokenizer, added: dict) -> Iterator[str | int | None]:
    # Compare the reversible byte alphabet. Unicode decode can collapse invalid
    # byte sequences to identical replacement characters. Keep *every* added
    # token distinct, even if its spelling could also be built out of BPE IDs.
    buf = []
    lookup = backend.model.id_to_token
    for token in ids:
        if token in added:
            yield "".join(buf)
            buf.clear()
            yield token
        else:
            piece = lookup(token)
            if piece is None:
                yield None
                return
            buf.append(piece)
    yield "".join(buf)


def reuse_prefix(
    backend: Tokenizer,
    eos: int,
    previous: list[int],
    prompt: list[int],
) -> list[int]:
    """Return the canonical prompt unchanged unless its entire prefix is provably equivalent."""
    if not previous or previous[-1] != eos or previous == prompt[: len(previous)]:
        return prompt
    if (
        not isinstance(backend, Tokenizer)
        or not isinstance(backend.decoder, decoders.ByteLevel)
        or not isinstance(backend.model, models.BPE)
    ):
        return prompt
    added = backend.get_added_tokens_decoder()
    if eos not in added:
        return prompt

    end = 0
    for _ in range(previous.count(eos)):
        try:
            end = prompt.index(eos, end) + 1
        except ValueError:
            return prompt
    if end == len(prompt):
        return prompt
    # Skip equal token IDs before the first BPE difference.
    start = next((i for i, (a, b) in enumerate(zip(previous, prompt[:end])) if a != b), 0)
    old = list(_pieces(previous[start:], backend, added))
    # ByteLevel can decode a non-byte-alphabet piece verbatim. Reject those too.
    if any(piece is None or (isinstance(piece, str) and not _BYTE_ALPHABET.issuperset(piece)) for piece in old):
        return prompt
    if old != list(_pieces(prompt[start:end], backend, added)):
        return prompt
    return previous + prompt[end:]
