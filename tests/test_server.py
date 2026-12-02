import json
from pathlib import Path
import sys
import threading
import unittest
from urllib import request, error
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import server


class DatasetTests(unittest.TestCase):
    def setUp(self):
        self.data = json.loads((server.ROOT / "data/style-pairs.json").read_text())["dataset"]

    def test_preset_and_leakage(self):
        self.assertEqual(server.validate_dataset(self.data), [])
        self.data["pairs"][-1]["question"] = self.data["pairs"][0]["question"]
        self.assertTrue(any("Repeated question" in item for item in server.validate_dataset(self.data)))

    def test_pair_topic_must_match(self):
        self.data["pairs"][0]["desired_prompt"] = "Tell me about boats."
        self.assertTrue(any("exact question" in item for item in server.validate_dataset(self.data)))

    def test_validated_pairs_fit_worker_limits(self):
        pairs = []
        for index in range(40):
            question = f"Explain example {index}."
            pairs.append({"id": f"example-{index}", "question": question,
                          "reduce_prompt": question + " Use pirate wording.",
                          "desired_prompt": question + " Use plain wording.",
                          "split": "train" if index < 32 else "test"})
        self.data["pairs"] = pairs
        self.assertEqual(server.validate_dataset(self.data), [])
        server.validate_request({"dataset": self.data})

        self.data["pairs"].append({**pairs[-1], "id": "example-40", "question": "Explain example 40.",
                                    "reduce_prompt": "Explain example 40. Use pirate wording.",
                                    "desired_prompt": "Explain example 40. Use plain wording."})
        self.assertTrue(server.validate_dataset(self.data))

        self.data["pairs"].pop()
        self.data["pairs"][31]["split"] = "test"
        self.assertTrue(server.validate_dataset(self.data))

        self.data["pairs"][31]["split"] = "train"
        self.data["pairs"][32]["split"] = "train"
        self.assertTrue(server.validate_dataset(self.data))

    def test_generated_data_is_split_and_unreviewed(self):
        pairs = [{"question": p["question"], "reduce_instruction": "Answer with pirate wording.",
                  "desired_instruction": "Answer with ordinary wording."} for p in self.data["pairs"][:4]]
        with patch.object(server, "completion", return_value={"text": json.dumps({"pairs": pairs}), "model": "test-model"}):
            result = server.generate_dataset({"topic": "Science", "reduce": "pirate", "desired": "plain", "count": 4, "model": "test"})
        self.assertEqual([p["split"] for p in result["dataset"]["pairs"]], ["train", "train", "test", "test"])
        self.assertFalse(result["provenance"]["reviewed"])

    def test_generation_rejects_wrong_count(self):
        with patch.object(server, "completion", return_value={"text": '{"pairs":[]}', "model": "test"}):
            with self.assertRaisesRegex(ValueError, "Expected 4 pairs; the model returned 0"):
                server.generate_dataset({"topic": "Science", "reduce": "pirate", "desired": "plain", "count": 4, "model": "test"})

    def test_generation_accepts_observed_key_pairs_alias(self):
        pairs = [{"question": f"Explain example {i}.", "reduce_instruction": "Use pirate wording.",
                  "desired_instruction": "Use plain wording."} for i in range(4)]
        with patch.object(server, "completion", return_value={"text": json.dumps({"key pairs": pairs}), "model": "test"}) as complete:
            result = server.generate_dataset({"topic": "Science", "reduce": "pirate", "desired": "plain", "count": 4, "model": "test"})
        self.assertIn('property named "pairs"', complete.call_args.kwargs["system"])
        self.assertEqual(len(result["dataset"]["pairs"]), 4)

    def test_generation_uses_requested_count_when_model_returns_extra(self):
        pairs = [{"question": f"Explain example {i}.", "reduce_instruction": "Use pirate wording.",
                  "desired_instruction": "Use plain wording."} for i in range(5)]
        with patch.object(server, "completion", return_value={"text": json.dumps({"pairs": pairs}), "model": "test"}):
            result = server.generate_dataset({"topic": "Science", "reduce": "pirate", "desired": "plain", "count": 4, "model": "test"})
        self.assertEqual(len(result["dataset"]["pairs"]), 4)
        self.assertIn("first 4 used", result["provenance"]["note"])

    def test_endpoint_rejects_insecure_urls_and_embedded_credentials(self):
        for address in ("http://example.com/v1", "http://localhost.example.com/v1", "https://user:pass@example.com/v1"):
            with self.subTest(address=address), self.assertRaises(ValueError):
                server.api_call(address, "/models")

    def test_hosted_https_endpoint_uses_bearer_authentication(self):
        with patch.object(server.request, "build_opener") as build_opener:
            open_endpoint = build_opener.return_value.open
            open_endpoint.return_value.__enter__.return_value.read.return_value = b'{"data":[]}'
            result = server.api_call("https://example.com/v1/", "/models", "test-key")
        request = open_endpoint.call_args.args[0]
        self.assertEqual(request.full_url, "https://example.com/v1/models")
        self.assertEqual(request.get_header("Authorization"), "Bearer test-key")
        self.assertEqual(result, {"data": []})


class HTTPTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.http = server.ThreadingHTTPServer(("127.0.0.1", 0), server.Handler)
        cls.thread = threading.Thread(target=cls.http.serve_forever, daemon=True)
        cls.thread.start()
        cls.base = f"http://127.0.0.1:{cls.http.server_port}"

    @classmethod
    def tearDownClass(cls):
        cls.http.shutdown()
        cls.http.server_close()

    def post(self, route, payload, **headers):
        return request.urlopen(request.Request(self.base + route, data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json", **headers}), timeout=3)

    def test_public_recordings(self):
        for route in server.RECORDS:
            with self.subTest(route=route), request.urlopen(self.base + route, timeout=3) as response:
                self.assertIsInstance(json.load(response), dict)
        from tools.live_apertus_compare import prepared_cases
        import hashlib
        stage, cases = prepared_cases()
        self.assertEqual(hashlib.sha256(cases[0]["prompt"].encode()).hexdigest(), stage["match"]["prompt_sha256"])
        self.assertEqual([case["id"] for case in cases], list(server.APERTUS_LIVE_CASES))

    def test_compare_matches_prompt_and_settings(self):
        config = {"base_url": "http://localhost:1234/v1", "baseline_model": "original", "edited_model": "edited", "prompt": "Explain ice.", "max_tokens": 64, "seed": 42, "temperature": 0}
        with patch.object(server, "completion", return_value={"text": "fixture"}) as complete:
            with self.post("/api/compare", config) as response:
                output = json.load(response)
        self.assertEqual(complete.call_count, 2)
        self.assertEqual(complete.call_args_list[0].args[2:], complete.call_args_list[1].args[2:])
        self.assertEqual(complete.call_args_list[0].kwargs, complete.call_args_list[1].kwargs)
        self.assertEqual(output["settings"]["seed"], 42)

    def test_cross_origin_cannot_launch_job(self):
        with self.assertRaises(error.HTTPError) as caught:
            self.post("/api/edit", {}, Origin="https://example.com")
        self.assertEqual(caught.exception.code, 400)

    def test_malformed_payload_is_actionable(self):
        with self.assertRaises(error.HTTPError) as caught:
            self.post("/api/compare", {"max_tokens": "nope"})
        self.assertEqual(caught.exception.code, 400)


if __name__ == "__main__":
    unittest.main()
