#function to generate an evidence-grounded answer and validate citations via src.answerer
from src.answerer import answer_question

def generate(question: str, retrieved_chunks: list[dict]) -> dict:
    """Generate an evidence-grounded answer and validate citations via src.answerer."""
    return answer_question(question, retrieved_chunks)
