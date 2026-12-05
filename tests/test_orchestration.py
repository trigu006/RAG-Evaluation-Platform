from langchain_core.documents import Document

from src.enterprise_policy_rag.orchestration.run_rag_evaluations import run_rag_evaluations

class FakeRetriever:
    def invoke(self, question):
        return [
            Document(id='15848c48-c624-47aa-97e0-ae4958e7f38f', metadata={'section_title': '3. Sick Time', 'document_title': 'Northstar Analytics, Inc.'}, page_content='## 3. Sick Time  \nFull-time employees receive **six paid sick days per calendar year**.  \nSick time is separate from PTO.')
            ]

def test_run_rag_evaluations_success(monkeypatch):

    def fake_generate_answer(sections, generator, question):
        return {
            'answer': '6 days',
            'answerable': True
            }

    def fake_semantic_answer_sufficiency_at_k_(sections, question, embedding_model, threshold):
        return 0.9, 1

    questions = [
        {
            "id": "sick_003",
            "question": "How many sick days are employees entitled to per year?",
            "section_title": "3. Sick Time",
            "answer": "6 days",
            "answerable": True
        }
    ]

    monkeypatch.setattr(
        'src.enterprise_policy_rag.orchestration.run_rag_evaluations.generate_answer',
        fake_generate_answer
        )

    # Replace the semantic_answer_sufficiency_at_k function with the fake one to avoid dependency on the embedding model and threshold
    monkeypatch.setattr(
        'src.enterprise_policy_rag.orchestration.run_rag_evaluations.semantic_answer_sufficiency_at_k_',
        fake_semantic_answer_sufficiency_at_k_
        )

    results, scores = run_rag_evaluations(
            retriever=FakeRetriever(),
            generator=None,
            questions=questions,
            embedding_model=None
        )

    assert results[0]['predicted_answerable'] is True
    assert results[0]['hit_at_k_score'] == 1.0
    assert results[0]['reciprocal_rank'] == 1.0
    assert results[0]['hit'] == 1.0

    assert scores['answerability_accuracy'] == 1.0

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
        embedding_model=None
    )

    assert results[0]['predicted_answerable'] is False
    assert results[0]['hit_at_k_score'] is None
    assert results[0]['reciprocal_rank'] is None
    assert results[0]['hit'] is None

    assert scores['answerability_accuracy'] == 1.0