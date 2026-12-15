import unittest
from api.platform_knowledge import platform_knowledge
from api.ask_tools import execute
from api.ask_assistant import AssistantRequest, answer

class PlatformKnowledgeTests(unittest.TestCase):
    def test_destinations(self):
        registry = platform_knowledge()
        self.assertEqual(set(p["id"] for p in registry["pages"]),
                         {"overview", "bulletin", "regime", "market", "workspace", "ask", "backtest", "about"})
        self.assertEqual(len(registry["core_pages"]), 6)

    def test_introduction_modes(self):
        responses = {}
        for style in ("auto", "adaptive", "simple", "detailed", "technical"):
            response = answer(AssistantRequest(question="Who are you?", response_style=style))
            self.assertIn("Volarix", response)
            self.assertIn("navigating Volarix", response)
            self.assertNotIn("Sabina", response)
            responses[style] = response
        self.assertEqual(responses["auto"], responses["adaptive"])
        self.assertEqual(len(set(responses.values())), 4)
        for name in ("Overview", "Market Bulletin", "Regime Analysis", "Market Explorer", "My Workspace", "Ask Volarix"):
            self.assertIn(name, responses["detailed"])

    def test_tool_validation(self):
        self.assertEqual(execute("platform_knowledge", {"page": "market"}, {})["id"], "market")
        for args in ({"page": "settings"}, {"page": "research"}, {"page": []}, {"extra": True}):
            self.assertIn("error", execute("platform_knowledge", args, {}))
