"""Fetch the metadata of every reference from arXiv and Crossref into references.json.

    python paper/source/references.py

Titles, authors and years in the bibliography are copied from there, never typed.
"""
from __future__ import annotations

import html
import json
import re
import time
import urllib.parse
import urllib.request
from pathlib import Path

ARXIV = dict(
    lora="2106.09685", qlora="2305.14314", llmint8="2208.07339", adam8bit="2110.02861", checkpointing="1604.06174",
    checkmate="1910.02653", selective="2205.05198", zerooffload="2101.06840", zeroinfinity="2104.07857",
    flexgen="2303.06865", lohan="2403.06504", lspoffload="2406.10181", poet="2207.07697", tiny256="2206.15472",
    pocketllm="2407.01031", mobilefinetuner="2512.08211", dbouk="2606.19528", pact="2610.25048", ladder="2512.14237",
    llmem="2404.10933", lorafa="2308.03303", hubner="2502.05317", feng="2501.14925", benazir="2508.08531",
    rdma="2609.18066", mccl="2610.39029", voxcpm="2509.24650", voxcpm2="2606.06928", khmer="2606.26618", voicetailor="2408.14739",
    purwar="2603.10904", decodability="2610.29345", flowmatching="2210.02747", dit="2212.09748", adamw="1711.05101",
    pytorch="1912.01703", bfloat16="1905.12322", ecapa="2005.07143", selsam="1706.08605",
)
DOI = dict(
    revolve="10.1145/347837.347846", dnnmem="10.1145/3368089.3417050", lean4="10.1007/978-3-030-79876-5_37",
    mathlib="10.1145/3372885.3373824",
)
AGENT = {"User-Agent": "reference-checker/1.0"}


def get(url: str) -> str:
    for attempt in range(8):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=AGENT), timeout=60) as answer:
                return answer.read().decode("utf-8")
        except OSError:
            time.sleep(15 * (attempt + 1))
    raise SystemExit(f"no answer from {url}")


def clean(text: str) -> str:
    return html.unescape(re.sub(r"<[^>]+>", "", re.sub(r"\s+", " ", text))).strip()


def from_arxiv(ids):
    found = {}
    for i in range(0, len(ids), 20):
        feed = get("https://export.arxiv.org/api/query?max_results=20&id_list=" + ",".join(ids[i : i + 20]))
        for entry in feed.split("<entry>")[1:]:
            field = lambda name: clean((re.search(rf"<{name}[^>]*>(.*?)</{name}>", entry, re.S) or [0, ""])[1])
            key = re.sub(r"v\d+$", "", field("id").split("/abs/")[-1])
            found[key] = dict(
                title=field("title"), authors=[clean(a) for a in re.findall(r"<name>(.*?)</name>", entry)],
                year=int(field("published")[:4]), venue=field("arxiv:journal_ref"), comment=field("arxiv:comment"),
            )
        time.sleep(4)
    return found


def from_crossref(doi):
    data = json.loads(get("https://api.crossref.org/works/" + urllib.parse.quote(doi)))["message"]
    date = data.get("published-print") or data.get("published") or data["issued"]
    return dict(
        title=clean(data["title"][0]), authors=[f"{a.get('given', '')} {a['family']}".strip() for a in data["author"]],
        year=date["date-parts"][0][0], venue=clean((data.get("container-title") or [""])[0]), pages=data.get("page", ""),
    )


def main():
    records = {}
    found = from_arxiv(list(ARXIV.values()))
    for key, number in ARXIV.items():
        records[key] = dict(arxiv=number, **found[number])
    for key, doi in DOI.items():
        records[key] = dict(doi=doi, **from_crossref(doi))
        time.sleep(1)
    path = Path(__file__).with_name("references.json")
    path.write_text(json.dumps(records, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    for key, r in records.items():
        print(f"{key:16s} {r['year']}  {r['authors'][0]} ({len(r['authors'])})  {r['title'][:90]}  | {r['venue'][:50]}")


if __name__ == "__main__":
    main()
