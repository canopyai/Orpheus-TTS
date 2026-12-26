import asyncio
import runpy
import sys
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import torch


def decode_frames(codes):
    # Mark each frame with its first code, without downloading SNAC weights.
    return torch.repeat_interleave(codes[0].float().unsqueeze(1), 2048, dim=2) / 8


class DecoderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Load just the decoder so these tests don't need the vLLM engine.
        path = Path(__file__).resolve().parents[1] / "orpheus_tts" / "decoder.py"
        with patch.dict(sys.modules, snac=Mock()), patch.dict("os.environ", SNAC_DEVICE="cpu"):
            decoder = runpy.run_path(str(path))
        decoder["model"].decode.side_effect = decode_frames
        cls.decode = staticmethod(decoder["tokens_decoder"])

    async def decode_stream(self, count):
        async def tokens():
            for i in range(count):
                yield f"<custom_token_{10 + (i % 7) * 4096 + i // 7 + 1}>"

        return [chunk async for chunk in self.decode(tokens())]

    def check_stream(self, count, expected):
        chunks = asyncio.run(self.decode_stream(count))
        self.assertEqual(len(chunks), len(expected))
        for chunk, frames in zip(chunks, expected):
            samples = np.repeat(frames, 2048) * 32767 / 8
            np.testing.assert_array_equal(np.frombuffer(chunk, dtype=np.int16), samples.astype(np.int16))

    def test_short_stream_decodes_only_complete_frames(self):
        for count in (0, 6, 7, 10, 14, 20, 21, 27):
            with self.subTest(count=count):
                frames = list(range(1, count // 7 + 1))
                self.check_stream(count, [frames] if frames else [])

    def test_streaming_windows_are_not_replayed_at_end(self):
        for count in (28, 29, 34, 35):
            with self.subTest(count=count):
                self.check_stream(count, [[2], [3]] if count == 35 else [[2]])
