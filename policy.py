import json
import os
import re

import minhash

BANDS = 64  


def _alnum(text):
    return re.sub(r"[^a-z0-9]", "", str(text or "").lower())

class Tickets:
    threshold = 0.60  

    def text(self, r):
        return "%s\n%s" % (r["subject"], r["body"])

    def key(self, r):
        return (_alnum(r["product"]), _alnum(r["error_code"]), _alnum(r["platform"]))

    def answer(self, r):
        return {"resolution_id": r["resolution_id"]}


class Bugs:
    threshold = 0.30   

    def text(self, r):
        return "%s\n%s\n%s" % (r["title"], r["body"], r.get("stacktrace", ""))

    def key(self, r):
        frame = re.sub(r":\d+", "", r["top_frame"].lower()).replace(".py", "")
        frame = re.sub(r"[/.:]+", ".", frame).strip(".")
        series = ".".join(re.findall(r"\d+", r["version"])[:2])
        return (r["exception"].split(".")[-1].lower(), frame, series)

    def answer(self, r):
        return {"component": r["component"], "root_cause": r["root_cause"]}


class Docs:
    threshold = 0.15  
    ID = re.compile(r"\b(CHG|INC|POL)-\d{3,4}\b|\bREL-\d+\.\d+\b", re.I)
    STATUS = [("approved", ("approv", "authoris", "authoriz")),
              ("rejected", ("reject", "declin")),
              ("request", ("request", "pending")),
              ("resolved", ("resolv", "closed")),
              ("open", ("ongoing", "under investigation")),
              ("final", ("effective", "in force")),
              ("draft", ("draft", "for comment"))]

    def text(self, r):
        return "%s\n%s" % (r["title"], r["body"])

    def key(self, r):
        found = self.ID.search(r["title"]) or self.ID.search(r["body"])
        ident = found.group(0).upper() if found else None
        if ident is None or ident.startswith("REL"):
            return (ident, None)
        body = r["body"].lower()
        status = next((name for name, stems in self.STATUS
                       if any(stem in body for stem in stems)), None)
        return (ident, status)

    def answer(self, r):

        return {"category": r["category"], "duplicate_of": r["hid"]}


class Citations:
    threshold = 0.15   

    def __init__(self, env_dir):
        with open(os.path.join(env_dir, "db.json"), encoding="utf-8") as handle:
            db = json.load(handle)
        self.venue = {}
        for venue in db.get("venues", []):
            canon = _alnum(venue["abbrev"][0] if venue.get("abbrev") else venue["name"])
            for name in [venue["name"]] + list(venue.get("abbrev", [])):
                self.venue[_alnum(name)] = canon

    def text(self, r):
        return r["raw"]

    @staticmethod
    def _author(name):
        name = name.strip()
        if _alnum(name) == "etal":
            return ("etal", "")
        if "," in name:
            surname, given = name.split(",", 1)
        else:
            parts = name.split()
            surname, given = parts[-1], " ".join(parts[:-1])
        return (_alnum(surname), _alnum(given)[:1])

    def key(self, r):
        c = r["citation"]
        doi = str(c.get("doi") or "").lower().strip()
        doi = re.sub(r"^(https?://(dx\.)?doi\.org/|doi:\s*)", "", doi)
        title = " ".join(re.findall(r"[a-z0-9]+", str(c.get("title", "")).lower()))
        authors = tuple(self._author(a) for a in c.get("authors", []))
        venue = self.venue.get(_alnum(c.get("venue")), _alnum(c.get("venue")))
        return (doi, title, authors, venue, str(c.get("year", "")))

    def answer(self, r):
        return r["verdict"]


class Corpus:
    """hosts, configs, code, threads, revisions, logs: same scenario, kind and target."""
    threshold = 0.15   

    def text(self, r):
        return "%s\n%s" % (r["subject"], r["body"])

    def key(self, r):
        return (_alnum(r["scenario"]), _alnum(r["kind"]), _alnum(r.get("target")))

    def answer(self, r):
        return r["answer"]


RULES = {"tickets": Tickets, "bugs": Bugs, "docs": Docs, "citations": Citations}


def rules_for(dataset, env_dir):
    rule = RULES.get(dataset)
    if rule is Citations:
        return Citations(env_dir)
    return rule() if rule else Corpus()

class TaskReuse:
    def __init__(self, dataset, env_dir, threshold=None, validate=True):
        """validate=False skips the field check (similarity only): an ablation, never the default."""
        self.rules = rules_for(dataset, env_dir)
        self.validate = validate
        override = threshold if threshold is not None else os.environ.get("MINHASH_THRESHOLD")
        self.threshold = float(override) if override is not None else self.rules.threshold
        self.index = minhash.MinHashIndex(bands=BANDS)
        self.entries = {}  # index key -> (validation key, answer)
        with open(os.path.join(env_dir, "history.jsonl"), encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    record = json.loads(line)
                    self._add("H:" + record["hid"], record, self.rules.answer(record))

    def _add(self, name, record, answer):
        self.index.add(name, self.rules.text(record))
        self.entries[name] = (self.rules.key(record), answer)

    def lookup(self, task):
        """Return {"answer", "source", "similarity"} to reuse, or None to run the agent."""
        key = self.rules.key(task)
        valid = [(sim, name) for sim, name in
                 self.index.query(self.rules.text(task), min_sim=self.threshold)
                 if not self.validate or self.entries[name][0] == key]
        if not valid:
            return None
        answers = {json.dumps(self.entries[name][1], sort_keys=True) for _, name in valid}
        if len(answers) > 1:
            return None 
        sim, name = valid[0]
        return {"answer": self.entries[name][1], "source": name[2:], "similarity": round(sim, 3)}

    def add(self, task, answer):
        """Index a newly solved task. The runner calls this only after verify.py passed."""
        self._add("T:" + task["tid"], task, answer)
