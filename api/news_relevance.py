"""Filter market news without changing article URLs or images."""
import re

MARKET = re.compile(r"\b(?:stock markets?|equity markets?|stocks?|shares?|wall street|s&p\s*500|nasdaq|dow(?: jones)?|vix|volatility|federal reserve|fed rate|interest rates?|treasury yields?|bond yields?|inflation|recession|gdp|unemployment|payrolls|central banks?|earnings|buybacks?|market selloff|market rally|credit spreads?)\b", re.I)
RETAIL = re.compile(r"\b(?:holiday deals?|black friday|cyber monday|discounts?|coupon codes?|shopping deals?|watch bands?|gift guides?|best deals?|save \$|on sale)\b", re.I)

def relevant_articles(articles):
    selected, seen = [], set()
    for article in articles:
        title = article.get("title") or ""
        url = article.get("url") or ""
        source = article.get("source") or {}
        if not title or title == "[Removed]" or not url.startswith(("https://", "http://")) or not source.get("name") or not article.get("publishedAt"):
            continue
        if RETAIL.search(title) or not MARKET.search(title):
            continue
        key = title.casefold().strip()
        if key in seen or url in seen:
            continue
        seen.update((key, url))
        selected.append(article)
    return selected
