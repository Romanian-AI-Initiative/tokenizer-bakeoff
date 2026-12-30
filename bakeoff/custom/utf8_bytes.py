"""UTF-8 bytes as tokens: the byte-level floor (1 byte per token) and the example custom tokenizer.

Its chars/token is the text's characters per UTF-8 byte, so it shows the Romanian byte premium
directly. Byte-level models (ByT5, H-Net) see text this way.

Registry entry:

    - name: utf8-bytes
      kind: custom
      entrypoint: bakeoff.custom.utf8_bytes:load
"""

from __future__ import annotations

from collections.abc import Sequence


class UTF8Bytes:
    vocab_size = 256

    def encode(self, text: str) -> list[int]:
        return list(text.encode("utf-8"))

    def decode(self, ids: Sequence[int]) -> str:
        # Like byte-level BPE decoders: an incomplete UTF-8 sequence becomes U+FFFD.
        return bytes(ids).decode("utf-8", errors="replace")


def load() -> UTF8Bytes:
    return UTF8Bytes()
