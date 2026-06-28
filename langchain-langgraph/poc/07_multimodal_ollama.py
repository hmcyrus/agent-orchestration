"""
07 - Multimodal (vision) input with a local model.

qwen3.5:4b reports the 'vision' capability, so this runs fully locally. Claude
Sonnet 4.6 accepts the SAME message shape -- run with LC_PROVIDER=claude to try.
A tiny sample PNG is generated with the stdlib (no Pillow), so it's self-contained.
"""
import base64
import os
import struct
import zlib

from langchain_core.messages import HumanMessage

from _models import get_model, as_text, banner

PROVIDER = os.getenv("LC_PROVIDER", "ollama")  # vision demo defaults to local
SAMPLE = "sample.png"


def _png_chunk(tag: bytes, data: bytes) -> bytes:
    return (
        struct.pack(">I", len(data))
        + tag + data
        + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
    )


def make_sample_png(path: str, w: int = 128, h: int = 128) -> None:
    """Write a valid RGB PNG: a yellow square on a blue background."""
    raw = bytearray()
    for y in range(h):
        raw.append(0)  # PNG filter type 0 for this scanline
        for x in range(w):
            if 40 <= x < 88 and 40 <= y < 88:
                raw += bytes((255, 220, 0))   # yellow square
            else:
                raw += bytes((30, 90, 200))   # blue background
    with open(path, "wb") as f:
        f.write(b"\x89PNG\r\n\x1a\n")
        f.write(_png_chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)))
        f.write(_png_chunk(b"IDAT", zlib.compress(bytes(raw))))
        f.write(_png_chunk(b"IEND", b""))


def main():
    if not os.path.exists(SAMPLE):
        make_sample_png(SAMPLE)
        print(f"(generated {SAMPLE}: a yellow square on a blue background)")

    b64 = base64.b64encode(open(SAMPLE, "rb").read()).decode()

    llm = get_model(PROVIDER)
    banner(PROVIDER, llm)

    # LangChain 1.x standard multimodal content block:
    message = HumanMessage(content=[
        {"type": "text", "text": "Describe this image in one sentence."},
        {
            "type": "image",
            "source_type": "base64",
            "data": b64,
            "mime_type": "image/png",
        },
        # If your version rejects the block above, use the OpenAI-style form:
        # {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
    ])

    print("\n--- vision answer ---")
    print(as_text(llm.invoke([message])))


if __name__ == "__main__":
    main()
