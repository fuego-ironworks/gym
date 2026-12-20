"""Collect discovery leads from a fixed selection of DOJ and FTC case pages.

python discover.py scratch_cache > discovery.tsv
Requires requests, beautifulsoup4 and Poppler pdftotext. Use a fresh cache for a new
snapshot. This is mechanical triage only. Neither the anchor nor the page hints
establish the allegation, the outcome, the identity of a speaker or a filing date.
The hints are one-based PDF page numbers, not printed pagination.
"""
import csv
import hashlib
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urljoin, urlsplit
import requests
from bs4 import BeautifulSoup

DOJ = "https://www.justice.gov/"
FRAUD = DOJ + "criminal/criminal-fraud/case/"
VNS = DOJ + "criminal/criminal-vns/"
SEEDS = {
    "education": [ "https://www.ftc.gov/legal-library/browse/cases-proceedings/"+slug for slug in
                  ("182-3175-x200032-online-trading-academy", "2023198-warrior-trading-inc-ftc-v",
                   "2023073-x210014-ragingbullcom")],
    "market_conduct": [FRAUD+slug for slug in (
        "yuchun-bruce-mao", "tower-research-capital-llc", "propex-derivatives-pty-ltd",
        "krishna-mohan", "kamaldeep-gandhi", "us-v-christian-trunz",
        "united-states-v-john-edmonds", "united-states-v-jiongsheng-jim-zhao",
        "united-states-v-david-liew", "united-states-v-edward-bases",
        "united-states-v-corey-flaum", "united-states-v-navinder-singh-sarao")]
        + [VNS+slug for slug in ("united-states-v-andre-flotron",
           "bank-nova-scotia-deferred-prosecution-agreement-dpa", "case/united-states-v-mingran-wang")],
    "rates_fx": [DOJ+"atr/case/"+slug for slug in (
        "u-s-v-jason-katz", "us-v-citicorp", "us-v-barclays-plc-0", "us-v-jpmorgan-chase-co",
        "us-v-royal-bank-scotland-plc", "us-v-bnp-paribas-usa-inc", "us-v-christopher-cummins",
        "us-v-akshay-aiyer")]
        + [VNS+slug for slug in ("united-states-v-db-group-services-uk-limited-and-deutsche-bank-ag",
            "united-states-v-ubs-ag", "case/united-states-v-ubs-securities-japan-co-ltd",
            "case/united-states-v-royal-bank-scotland-plc-and-rbs-securities-japan-limited")]
        + [FRAUD+slug for slug in ("united-states-v-paul-robson",
            "united-states-v-co-peratieve-centrale-raiffeisen-boerenleenbank-ba")]
        + [DOJ+"criminal/fraud/sff/cases-libor-fx/rabobank/"+slug+".html" for slug in
           ("paul-thompson","tetsuya-motomura","takayuki-yagami","anthony-allen","anthony-conti")]
        + [DOJ+"criminal-fraud/sff/cases-libor-fx/rabobank/stewart-lee"]
}
TERMS = [re.compile(p,re.I) for p in (
    r'\b(chat(?:room|s|ted)?|instant messag\w*|e-?mail\w*|text messag\w*|transcript\w*|conversation\w*)\b',
    r'\b(bonus(?:es)?|commissions?|compensation|tuition|fees?|incentives?|earnings|profit(?:s|ability)?)\b')]


def digest(data):
    return hashlib.sha256(data).hexdigest()


def fetch(cache, url):
    f = cache/digest(url.encode())
    if not f.exists():
        response = requests.get(url, timeout=(12,40))
        response.raise_for_status()
        f.write_bytes(response.content)
    return f.read_bytes()


def anchors(cache, key):
    theme, url = key
    try:
        doc = BeautifulSoup(fetch(cache, url), "html.parser")
        name = " ".join(doc.find("h1").stripped_strings)
        found = {}
        for a in doc.select("main a[href]"):
            label = " ".join(a.get_text(" ", strip=True).split())
            target = urljoin(url,a["href"])
            parsed = urlsplit(target)
            if parsed.hostname not in {"www.justice.gov","www.ftc.gov"}:
                continue
            if not re.search(r"(?:\.pdf_?|/dl)$",parsed.path,re.I):
                continue
            if not label or re.search("victim|press release",label,re.I):
                continue
            found[target] = (theme,name,url,label,target)
            # Preserve the broken agency link alongside the corrected filename.
            if parsed.path.endswith(".pdf_"):
                found[target[:-1]] = (theme,name,url,label+" (trim trailing underscore)",target[:-1])
        if found:
            return list(found.values())
    except (requests.RequestException,AttributeError) as exc:
        print(url, exc,file=sys.stderr)
    return [(theme,"",url,"","")]


def scan(cache,row):
    url = row[-1]
    if not url:
        return row+("no_links","","","","")
    try:
        data = fetch(cache,url)
    except requests.RequestException as exc:
        print(url, exc, file=sys.stderr)
        return row+("unavailable","","","","")
    if b"%PDF-" not in data[:1024]:
        return row+("non_pdf","","","","")
    result = subprocess.run(["pdftotext","-","-"], input=data, capture_output=True)
    if result.returncode:
        return row+("extraction_error",digest(data),"","","")
    pages = result.stdout.decode("utf-8",errors="replace").split("\f")
    if not pages[-1].strip():
        pages.pop()
    hints = [",".join(str(i) for i,t in enumerate(pages,1) if p.search(t)) for p in TERMS]
    status = "text" if any(t.strip() for t in pages) else "no_text"
    return row+(status,digest(data),len(pages),*hints)


def main(cache):
    cache.mkdir(parents=True,exist_ok=True)
    writer = csv.writer(sys.stdout,delimiter="\t",lineterminator="\n")
    writer.writerow("theme case_name source_page link_label url status sha256 pages communication_pages payoff_pages".split())
    with ThreadPoolExecutor(max_workers=6) as pool:
        keys = [(theme,url) for theme in SEEDS for url in SEEDS[theme]]
        records = [row for group in pool.map(lambda k:anchors(cache,k),keys) for row in group]
        print(f"{len(keys)} case pages, {len(records)} candidate rows before grouping",file=sys.stderr)
        indexed = {}
        for row in pool.map(lambda r:scan(cache,r),sorted(records)):
            key = row[6] or row[4] or row[2]
            indexed.setdefault(key,row)
        writer.writerows([value if value != "" else "-" for value in row] for row in indexed.values())


if __name__ == "__main__":
    main(Path(sys.argv[1]))
