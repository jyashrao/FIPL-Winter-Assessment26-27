"""Unit tests for indexing repeatability, GraphRAG error-code linking, and hybrid retrieval."""

import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from solution.config import DEFAULT_PAST_TICKETS, get_settings
from solution.knowledge_graph import infer_module
from solution.retrieval import HybridRetriever, build_index


class TestRetrieval(unittest.TestCase):
    def test_index_is_repeatable_and_blocks_practice_file(self):
        settings = replace(get_settings(), enable_embeddings=False, gemini_api_key="")
        with tempfile.TemporaryDirectory() as tmp:
            idx_a = Path(tmp) / "a"
            idx_b = Path(tmp) / "b"
            build_index(DEFAULT_PAST_TICKETS, idx_a, settings, llm_client=None)
            build_index(DEFAULT_PAST_TICKETS, idx_b, settings, llm_client=None)
            self.assertEqual(
                (idx_a / "index.json").read_text(encoding="utf-8"),
                (idx_b / "index.json").read_text(encoding="utf-8"),
            )
            with self.assertRaises(ValueError):
                build_index(Path("data/tickets/practice_tickets.json"), idx_a, settings)

    def test_error_code_graph_match_ranks_exact_ticket_first(self):
        settings = replace(get_settings(), enable_embeddings=False, gemini_api_key="")
        with tempfile.TemporaryDirectory() as tmp:
            idx_dir = Path(tmp) / "idx"
            build_index(DEFAULT_PAST_TICKETS, idx_dir, settings, llm_client=None)
            retriever = HybridRetriever(idx_dir, settings)
            res = retriever.search("Our stock value run is hanging with error INV-VAL-900")
            top_ids = [item["doc"]["id"] for item in res["tickets"][:3]]
            self.assertTrue("T-10002" in top_ids or "T-10015" in top_ids)
            self.assertEqual(res["inferred_module"], "inventory")
            self.assertTrue(len(res["graph_paths"]) > 0)

    def test_module_inference_ignores_wrong_portal_module(self):
        # Portal says 'sales' but text + error code are clearly inventory
        inferred = infer_module(
            "Stock value run stopped with INV-VAL-900 during warehouse valuation",
            portal_module="sales",
        )
        self.assertEqual(inferred, "inventory")


if __name__ == "__main__":
    unittest.main()
