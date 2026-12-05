"""Build BibTeX entries from DOIs with the OpenAlex API (doi.org and Crossref
are not reachable from this machine). Keys follow the Zotero/Better BibTeX
pattern of the project: lower-case first-author surname + two-digit year,
with a, b, ... for duplicates."""
import json, sys, time, unicodedata, urllib.parse, urllib.request, re

def fetch(doi):
    url = "https://api.openalex.org/works/doi:" + urllib.parse.quote(doi, safe="/():")
    for _ in range(3):
        try:
            return json.load(urllib.request.urlopen(url, timeout=30))
        except Exception as e:
            err = e
            time.sleep(1)
    raise err

def ascii_name(s):
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z]", "", s.lower())

def latex_escape(s):
    for a, b in [("&", r"\&"), ("%", r"\%"), ("_", r"\_"), ("#", r"\#")]:
        s = s.replace(a, b)
    return s

def to_bib(w, key):
    au = []
    for a in w.get("authorships", []):
        name = a["author"]["display_name"]
        parts = name.split()
        au.append(f"{parts[-1]}, {' '.join(parts[:-1])}" if len(parts) > 1 else name)
    src = ((w.get("primary_location") or {}).get("source") or {})
    venue = src.get("display_name", "")
    bib = w.get("biblio") or {}
    typ = w.get("type")
    entry = "book" if typ == "book" else ("inproceedings" if typ in ("proceedings-article",) or "Lecture Notes" in venue else "article")
    if (w.get("doi") or "").find("arxiv") >= 0 or "arXiv" in venue:
        entry = "misc"
    f = {
        "author": " and ".join(au),
        "title": "{" + latex_escape(w.get("display_name") or w.get("title") or "") + "}",
        "year": str(w.get("publication_year", "")),
        "doi": (w.get("doi") or "").replace("https://doi.org/", ""),
    }
    if entry == "article":
        f["journal"] = latex_escape(venue)
    elif entry == "inproceedings":
        f["booktitle"] = latex_escape(venue)
    elif entry == "book":
        f["publisher"] = latex_escape(((src.get("host_organization_name")) or ""))
    elif entry == "misc":
        f["howpublished"] = latex_escape(venue)
    if bib.get("volume"): f["volume"] = bib["volume"]
    if bib.get("issue"): f["number"] = bib["issue"]
    if bib.get("first_page"):
        f["pages"] = bib["first_page"] + ("--" + bib["last_page"] if bib.get("last_page") and bib["last_page"] != bib["first_page"] else "")
    body = ",\n".join(f"  {k} = {{{v}}}" if not v.startswith("{") else f"  {k} = {v}" for k, v in f.items() if v)
    return f"@{entry}{{{key},\n{body}\n}}\n"

if __name__ == "__main__":
    # input lines: DOI [key]
    entries, keys = [], {}
    for line in open(sys.argv[1]):
        line = line.split("#")[0].strip()
        if not line:
            continue
        parts = line.split()
        doi = parts[0]
        w = fetch(doi)
        if len(parts) > 1:
            key = parts[1]
        else:
            first = w["authorships"][0]["author"]["display_name"].split()[-1] if w.get("authorships") else "anon"
            key = ascii_name(first) + str(w.get("publication_year", "00"))[-2:]
            if key in keys:
                keys[key] += 1
                key = key + "abcdefghij"[keys[key] - 1]
            else:
                keys[key] = 0
        entries.append(to_bib(w, key))
        print(f"{key:22s} {doi}", file=sys.stderr)
    open(sys.argv[2], "w").write("\n".join(entries))
