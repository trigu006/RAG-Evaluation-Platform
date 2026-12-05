from langchain_core.documents import Document

from src.enterprise_policy_rag.evaluation.retrieval import hit_at_k, mrr_

def test_hit_at_k_success():
    sections =[
        Document(id='d852867a-4de2-4e90-97db-18c8ed6bd8e8', metadata={'section_title': '3. Duration', 'document_title': 'Northstar Analytics, Inc.'}, page_content='## 3. Duration  \nEligible employees may receive up to **eight weeks of paid parental leave** for a qualifying event.'),
        Document(id='8a195eea-7c29-4f5c-858b-36c6dd71575a', metadata={'document_title': 'Northstar Analytics, Inc.', 'section_title': '8. Multiple Qualifying Events'}, page_content='Paid parental leave is limited to **eight weeks in a rolling 12-month period**, regardless of the number of qualifying events occurring during that'),
        Document(id='405a90b6-50a3-446f-b394-c1df2c78d809', metadata={'section_title': '7. Holidays During Parental Leave', 'document_title': 'Northstar Analytics, Inc.'}, page_content='## 7. Holidays During Parental Leave'),
        Document(id='affc2f95-8c57-49cc-83a5-3b1c6d477ab8', metadata={'document_title': 'Northstar Analytics, Inc.', 'section_title': '4. Compensation'}, page_content="## 4. Compensation  \nApproved parental leave is paid at **100% of the employee's regular base salary** for up to eight weeks.")
        ]

    question = {
        "id": "pto_001",
        "question": "How many months of parental leave do we have?",
        "section_title": "3. Duration",
        "answer": "Eight weeks",
        "answerable": True
    }

    assert hit_at_k(sections, question) == 1

def test_mrr():
    sections = [
        Document(id='9a5b4ab8-5691-4136-953c-3e34e0da7a74', metadata={'section_title': '9. Relationship to Other Northstar Documents', 'document_title': 'Northstar Analytics, Inc.'}, page_content='Information about the 401(k) Plan that appears in an employee handbook, onboarding guide, presentation, email, or other informal communication does'),
        Document(id='7e8628fb-8115-4b24-aa81-bc5406215250', metadata={'document_title': 'Northstar Analytics, Inc.', 'section_title': '1. Employee Eligibility'}, page_content='## 1. Employee Eligibility  \nFull-time and part-time employees become eligible to participate after completing **90 days of service**.'),
        Document(id='320462a1-24c9-4bc0-9cb2-131496ee7009', metadata={'section_title': '1. Employee Eligibility', 'document_title': 'Northstar Analytics, Inc.'}, page_content='An eligible employee may begin making elective contributions on the first payroll period administratively practicable following completion of the'),
        Document(id='53f3c300-2537-4f33-b155-cf08b347ba12', metadata={'document_title': 'Northstar Analytics, Inc.', 'section_title': '10. Policy Authority'}, page_content='Northstar Analytics 401(k) Plan')
        ]

    question = {
            "id": "401k_002",
            "question": "When are employees eligible to participate in the 401(k) plan?",
            "section_title": "1. Employee Eligibility",
            "answer": "After completing 90 days of employment",
            "answerable": True
        }

    assert mrr_(sections, question) == 0.5