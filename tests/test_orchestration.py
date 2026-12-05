from langchain_core.documents import Document

from src.enterprise_policy_rag.orchestration.run_rag_evaluations import run_rag_evaluations

class FakeRetriever:
    def invoke(self, question):
        return [
            Document(id='test_id', metadata={'section_title': 'Test Section', 'document_title': 'Test Document'}, page_content='Test content')
            ]

def test_run_rag_evaluations_success(monkeypatch):
    pass

def test_run_rag_correct_abstention(monkeypatch):

    def fake_generate_answer(sections, generator, question):
        return {
            'answer': 'I cannot answer from the provided context.',
            'answerable': False
            }

    monkeypatch.setattr(
        'src.enterprise_policy_rag.orchestration.run_rag_evaluations.generate_answer',
        fake_generate_answer
        )

    questions = [
        {
            "id": "food_020",
            "question": "Can I bring my own mini fridge to the workplace?",
            "section_title": None,
            "answer": "No answer available",
            "answerable": False
        }
    ]

    results, scores = run_rag_evaluations(
        retriever=FakeRetriever(),
        generator=None,
        questions=questions,
        answerable_threshold=None
    )

    assert results[0]['predicted_answerable'] is False
    assert results[0]['hit_at_k_score'] is None
    assert results[0]['reciprocal_rank'] is None
    assert results[0]['hit'] is None

    assert scores['answerability_accuracy'] == 1.0