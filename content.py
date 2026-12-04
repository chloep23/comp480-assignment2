import difflib
import re

import minhash

MIN_CHARS = 600       
MIN_SIMILARITY = 0.6 
MAX_RATIO = 0.6      
BANDS = 32           
FOLD_TOOLS = ("read_file",)

_NUMBERED = re.compile(r"^\s*(\d+)\t(.*)$")   
_DIGITS = re.compile(r"\d+")


def _label(tool_name, args):
    main = args.get("path") or args.get("command") or args.get("pattern") or ""
    return "%s %s" % (tool_name, main) if main else tool_name


def _lines(output):
    """Split into content lines, dropping read_file's line-number prefixes."""
    lines = output.split("\n")
    numbered = [_NUMBERED.match(line) for line in lines if line]
    if numbered and all(numbered):
        return [m.group(2) if m else line
                for m, line in ((_NUMBERED.match(line), line) for line in lines)]
    return lines


class ContentReuse:
    """One instance per agent trajectory (a fresh one for each task)."""

    def __init__(self):
        self.index = minhash.MinHashIndex(bands=BANDS)
        self.seen = {}      # output id -> (label, lines), only outputs shown in full
        self.exact = {}     # full text -> label
        self.stats = {"outputs": 0, "folded": 0, "chars_in": 0, "chars_out": 0}

    def process(self, tool_name, args, output):
        """Return the text the model should see in place of `output`."""
        self.stats["outputs"] += 1
        self.stats["chars_in"] += len(output)
        result = self._fold(tool_name, args, output)
        if result is None:
            result = output
            self._remember(tool_name, _label(tool_name, args), output)
        else:
            self.stats["folded"] += 1
        self.stats["chars_out"] += len(result)
        return result

    def _remember(self, tool_name, label, output):
        if len(output) < MIN_CHARS or output in self.exact:
            return
        self.exact[output] = label
        if tool_name not in FOLD_TOOLS:
            return
        key = len(self.seen)
        self.seen[key] = (label, _lines(output))
        self.index.add(key, _DIGITS.sub("0", output))

    def _fold(self, tool_name, args, output):
        if len(output) < MIN_CHARS or output.startswith(("ERROR", "BLOCKED")):
            return None
        label = _label(tool_name, args)
        if output in self.exact:
            return "[reuse] %s: identical to the earlier result of `%s`." % (label, self.exact[output])
        if tool_name not in FOLD_TOOLS:
            return None

        matches = self.index.query(_DIGITS.sub("0", output), min_sim=MIN_SIMILARITY)
        if not matches:
            return None
        base_label, base = self.seen[matches[0][1]]
        new = _lines(output)
        folded = self._diff(label, base_label, base, new)
        if len(folded) > MAX_RATIO * len(output):
            return None  # not enough saved to be worth the indirection
        return folded

    @staticmethod
    def _diff(label, base_label, base, new):
        """Exact line diff of `new` against `base`, as a self-contained [reuse] note."""
        out = ["[reuse] %s: %d lines, the same as the earlier result of `%s` (%d lines) "
               "except for the changes below. Every other line equals `%s` exactly."
               % (label, len(new), base_label, len(base), base_label)]
        matcher = difflib.SequenceMatcher(None, base, new, autojunk=False)
        for op, b1, b2, n1, n2 in matcher.get_opcodes():
            if op == "equal":
                continue
            span = lambda a, b: "line %d" % (a + 1) if b - a == 1 else "lines %d-%d" % (a + 1, b)
            if op == "delete":
                out.append("[reuse] %s %s: not present here" % (base_label, span(b1, b2)))
                continue
            if op == "replace":
                out.append("[reuse] %s %s replaced by:" % (base_label, span(b1, b2)))
            else:  # insert
                out.append("[reuse] inserted after %s line %d:" % (base_label, b1))
            out.extend("%d\t%s" % (j + 1, new[j]) for j in range(n1, n2))
        return "\n".join(out)
