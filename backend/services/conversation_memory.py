"""
Conversation-aware query rewriting.
"""

class ConversationMemory:

    def rewrite(self, question, history):

        if not history:
            return question

        question_lower = question.lower()

        follow_up_words = [
            "it",
            "its",
            "they",
            "them",
            "that",
            "those",
            "these",
            "there",
            "this"
        ]

        if any(word in question_lower.split() for word in follow_up_words):

            previous_user_questions = [
                msg["content"]
                for msg in reversed(history)
                if msg["role"] == "user"
            ]

            if previous_user_questions:
                previous = previous_user_questions[0]

                return (
                    previous
                    + "\n"
                    + question
                )

        return question
