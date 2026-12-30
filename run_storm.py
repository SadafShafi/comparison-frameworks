"""Write an article with STORM, using the GWDG models and Open Search. STORM's own files are not changed.

Start Open Search first (start-open-search.ps1), then:
    .venv\\Scripts\\python run_storm.py "how coral reefs recover from bleaching"

The result is storm-books/<topic>/storm_gen_article_polished.txt, and article.md with its references.
STORM decides the length itself; more --perspectives and --turns give more research and a longer text.
"""
import argparse
import json
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "storm"))
SETTINGS = [ROOT / "Book-Folio" / ".env", ROOT / "Book-Folio" / "secrets.toml"]  # where the keys are kept
WANTED = {"GWDG_API_KEY", "GWDG_API_BASE", "OPEN_SEARCH_URL", "OPEN_SEARCH_KEY"}

for file in SETTINGS:
    if file.exists():
        for line in file.read_text(encoding="utf-8-sig").splitlines():
            name, found, value = line.partition("=")
            if found and name.strip() in WANTED:
                os.environ.setdefault(name.strip(), value.strip().strip("\"'"))

import dspy
import requests
from knowledge_storm import STORMWikiLMConfigs, STORMWikiRunner, STORMWikiRunnerArguments
from knowledge_storm.lm import LitellmModel

SEARCH_URL = os.environ.get("OPEN_SEARCH_URL", "http://127.0.0.1:8790/search")


class OpenSearchRM(dspy.Retrieve):
    """Open Search in the form STORM expects."""

    def __init__(self, k):
        super().__init__(k=k)
        self.usage = self.failed = 0

    def get_usage_and_reset(self):
        usage, self.usage = self.usage, 0
        return {"OpenSearchRM": usage}

    def forward(self, query_or_queries, exclude_urls=()):
        queries = [query_or_queries] if isinstance(query_or_queries, str) else query_or_queries
        self.usage += len(queries)
        found = []
        for query in queries:
            try:
                r = requests.post(SEARCH_URL, timeout=60, json={"query": query[:400], "max_results": self.k, "include_raw_content": True},
                                  headers={"Authorization": f"Bearer {os.environ.get('OPEN_SEARCH_KEY', '')}"})
                r.raise_for_status()
            except requests.RequestException as e:
                self.failed += 1
                print(f"Search failed: {type(e).__name__}", flush=True)
                continue
            for hit in r.json()["results"]:
                if hit["url"] in exclude_urls:
                    continue
                text = hit.get("raw_content") or ""
                snippets = [hit["content"]] + [text[i:i + 1000] for i in range(0, min(len(text), 8000), 1000)]
                found.append({"url": hit["url"], "title": hit["title"], "description": hit["content"][:300], "snippets": snippets})
        return found


class LMConfigs(STORMWikiLMConfigs):
    def log(self):
        """STORM writes its model settings to run_config.json: leave the key out."""
        return json.loads(re.sub(r'("api_key": )"[^"]*"', r'\1"(removed)"', json.dumps(super().log(), default=str)))


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("topic")
    parser.add_argument("--perspectives", type=int, default=3)
    parser.add_argument("--turns", type=int, default=3)
    parser.add_argument("--model", default="deepseek-v4-flash-0731")
    args = parser.parse_args()
    if not os.environ.get("GWDG_API_KEY"):
        sys.exit("GWDG_API_KEY was not found in Book-Folio's .env or secrets.toml.")
    try:
        requests.get(SEARCH_URL.rsplit("/", 1)[0] + "/health", timeout=5).raise_for_status()
    except requests.RequestException:
        sys.exit("Open Search is not running. Start it with start-open-search.ps1.")

    def lm(max_tokens):
        return LitellmModel(model="openai/" + args.model, max_tokens=max_tokens, temperature=1.0, top_p=0.9, timeout=120, num_retries=3,
                            api_key=os.environ["GWDG_API_KEY"], api_base=os.environ.get("GWDG_API_BASE", "https://chat-ai.academiccloud.de/v1"),
                            extra_body={"reasoning_effort": "none"})

    configs = LMConfigs()
    configs.set_conv_simulator_lm(lm(800))
    configs.set_question_asker_lm(lm(800))
    configs.set_outline_gen_lm(lm(1500))
    configs.set_article_gen_lm(lm(3000))
    configs.set_article_polish_lm(lm(8000))
    rm = OpenSearchRM(k=5)
    settings = STORMWikiRunnerArguments(output_dir=str(ROOT / "storm-books"), max_conv_turn=args.turns, max_perspective=args.perspectives,
                                        search_top_k=5, retrieve_top_k=5, max_thread_num=3)
    runner = STORMWikiRunner(settings, configs, rm)
    runner.run(topic=args.topic, do_research=True, do_generate_outline=True, do_generate_article=True, do_polish_article=True)
    runner.post_run()
    runner.summary()

    folder = Path(runner.article_output_dir)
    text = (folder / "storm_gen_article_polished.txt").read_text(encoding="utf-8")
    sources = json.loads((folder / "url_to_info.json").read_text(encoding="utf-8"))
    info = sources["url_to_info"]
    rows = sorted((n, url) for url, n in sources["url_to_unified_index"].items())
    cited = {int(n) for n in re.findall(r"\[(\d+)\]", text)}
    references = "\n\n".join(f"[{n}] {info[url]['title']}. {url}" for n, url in rows if n in cited)
    (folder / "article.md").write_text(f"{text}\n\n# References\n\n{references}\n", encoding="utf-8")
    print(f"Done: {len(text.split())} words, {len(cited)} sources cited, {rm.failed} failed searches\n{folder / 'article.md'}")


if __name__ == "__main__":
    main()
