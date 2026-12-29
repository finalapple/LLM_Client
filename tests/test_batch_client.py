import unittest
from unittest import mock
import batch_client

class _Resp:
    def __init__(self, payload): self._p = payload
    def raise_for_status(self): pass
    def json(self): return self._p

class BatchClientTest(unittest.TestCase):
    def test_create_inline_shape(self):
        seen = {}
        def fake_post(url, headers=None, json=None, timeout=None):
            seen.update(url=url, headers=headers, body=json)
            return _Resp({"name": "batches/1"})
        with mock.patch.object(batch_client.requests, "post", fake_post):
            job = batch_client.create_inline_batch("gemini-helium", ["hi"], api_key="k")
        self.assertEqual(job["name"], "batches/1")
        self.assertIn(":batchGenerateContent", seen["url"])
        req = seen["body"]["batch"]["input_config"]["requests"]["requests"][0]
        self.assertEqual(req["request"]["contents"][0]["parts"][0]["text"], "hi")
        self.assertEqual(seen["headers"]["x-goog-api-key"], "k")

    def test_extract_texts(self):
        job = {"dest": {"inlined_responses": [
            {"response": {"candidates": [{"content": {"parts": [{"text": "ok"}]}}]}}]}}
        self.assertEqual(batch_client.extract_texts(job), ["ok"])

    def test_extract_texts_rest_shape(self):
        job = {"metadata": {"output": {"inlinedResponses": {"inlinedResponses": [
            {"response": {"candidates": [{"content": {"parts": [{"text": "ok"}]}}]}}]}}}}
        self.assertEqual(batch_client.extract_texts(job), ["ok"])

if __name__ == "__main__":
    unittest.main()
