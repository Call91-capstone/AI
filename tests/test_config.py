import json
import os
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import load_env  # noqa: E402
from llm.client import LLMClient, get_client  # noqa: E402


class TestConfig(unittest.TestCase):
    def test_load_env(self):
        with tempfile.TemporaryDirectory() as d, mock.patch.dict(os.environ, {"LLM_MODEL": "기존값"}, clear=True):
            path = os.path.join(d, ".env")
            with open(path, "w", encoding="utf-8") as f:
                f.write('# 주석\n\nLLM_BASE_URL=http://x/v1?a=b\nLLM_API_KEY="가짜"\nLLM_MODEL=새값\n')
            load_env(path)
            self.assertEqual(os.environ["LLM_BASE_URL"], "http://x/v1?a=b")
            self.assertEqual(os.environ["LLM_API_KEY"], "가짜")
            self.assertEqual(os.environ["LLM_MODEL"], "기존값")

    def test_missing_file(self):
        load_env("/없는/경로/.env")

    def test_get_client(self):
        with mock.patch.dict(os.environ, {"LLM_BASE_URL": "http://x/v1", "LLM_API_KEY": "fake", "LLM_MODEL": ""}):
            c = get_client()
            self.assertEqual((c.api_key, c.model), ("fake", "default"))
        with mock.patch.dict(os.environ, {"LLM_BASE_URL": ""}):
            self.assertIsNone(get_client())

    def test_authorization_header(self):
        for key, expected in (("fake", "Bearer fake"), ("", None)):
            with mock.patch("llm.client.urllib.request.urlopen") as m:
                m.return_value.__enter__.return_value.read.return_value = json.dumps(
                    {"choices": [{"message": {"content": "ok"}}]}).encode()
                self.assertEqual(LLMClient("http://x/v1", "m", api_key=key).chat("s", "u"), "ok")
                self.assertEqual(m.call_args[0][0].get_header("Authorization"), expected)
                # urllib는 헤더 이름을 "User-agent"로 저장한다. 기본 UA면 학교 LLM이 403
                self.assertEqual(m.call_args[0][0].get_header("User-agent"), "Call91-AI/1.0")


if __name__ == "__main__":
    unittest.main()
