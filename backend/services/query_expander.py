"""
Expands user questions into retrieval-friendly queries.
"""

import re


class QueryExpander:

    SYNONYMS = {
        "prerequisite": [
            "requirement",
            "dependency",
            "mandatory",
            "before starting",
            "initial setup",
        ],
        "install": [
            "installation",
            "setup",
            "configure",
        ],
        "login": [
            "signin",
            "authentication",
            "credentials",
        ],
        "customer": [
            "client",
            "consumer",
        ],
        "create": [
            "add",
            "generate",
            "new",
        ],
        "delete": [
            "remove",
            "erase",
        ],
        "update": [
            "modify",
            "change",
            "edit",
        ],
    }

    def expand(self, question: str):

        expanded = [question]

        q = question.lower()

        for keyword, synonyms in self.SYNONYMS.items():

            if re.search(keyword, q):

                expanded.extend(synonyms)

        return " ".join(expanded)
