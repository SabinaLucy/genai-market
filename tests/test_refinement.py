import unittest
import pandas as pd
from api.historical_stats import historical_stats, observed_regime
from api.news_relevance import relevant_articles
from api.ask_assistant import _protected_reply

class RefinementTests(unittest.TestCase):
    def test_boundaries(self):
        self.assertEqual([observed_regime(x) for x in (19.99,20,22.75,29.99,30)], ["LOW","ELEVATED","ELEVATED","ELEVATED","CRISIS"])

    def test_repository_history(self):
        frame = pd.read_csv("data/processed/master_df.csv", index_col="date", parse_dates=True)
        for year, mean, regime, counts in [(2008,32.69260867,"CRISIS",[30,144,79]),(2020,29.25130439,"ELEVATED",[35,138,80])]:
            result = historical_stats(frame, f"{year}-01-01", f"{year}-12-31")
            self.assertEqual(result["observation_count"],253)
            self.assertAlmostEqual(result["mean_vix"],mean,places=5)
            self.assertEqual(result["last_regime"],regime)
            self.assertEqual(list(result["regime_counts"].values()),counts)

    def test_news(self):
        def article(title, i):
            return {"title":title,"url":f"https://example.com/{i}","source":{"name":"Example"},"publishedAt":"2026-12-15","urlToImage":"https://example.com/image.jpg"}
        good = article("Dow drops as Treasury yields rise",1)
        self.assertEqual(relevant_articles([good,good,article("Apple Watch holiday deals",2),article("OpenAI launches new app",3)]),[good])

    def test_compound_intro(self):
        answer = _protected_reply("Who are you and what can you help me with?", "detailed")
        self.assertIn("Market Explorer",answer)
        self.assertIn("navigating Volarix",answer)
