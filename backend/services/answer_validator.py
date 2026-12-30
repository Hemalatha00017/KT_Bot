"""
Checks whether the generated answer is actually supported
by the retrieved context.
"""

import re


class AnswerValidator:

    MIN_WORD_OVERLAP = 0.25

    def validate(self, answer: str, context: str):

        if "I couldn't find this information" in answer:
            return True

        answer_words = {
            w.lower()
            for w in re.findall(r"\w+", answer)
            if len(w) > 3
        }

        context_words = {
            w.lower()
            for w in re.findall(r"\w+", context)
            if len(w) > 3
        }

        if not answer_words:
            return False

        overlap = len(answer_words & context_words)

        ratio = overlap / len(answer_words)

        return ratio >= self.MIN_WORD_OVERLAP
