"""The task as the answering model sees it: system prompt and user message.

Shared by evaluation (every benchmark item is asked this way) and synthetic training data (SFT
conversations use the same format), so training and evaluation see exactly the same task.
Model output contract: {"answerable": bool, "cited": [clause ids], "answer": str}.
"""
from azqanun.common.tax_code import NO_ANSWER

SYSTEM_PROMPT = f"""Sən Azərbaycan Respublikasının Vergi Məcəlləsi üzrə köməkçisən.
Sənə sual və Vergi Məcəlləsindən bir neçə mətn parçası verilir. Yalnız bu parçalara əsaslanaraq cavab ver.

Qaydalar:
- Cavabı yalnız verilən parçalardan götür. Öz biliyindən heç nə əlavə etmə.
- Cavab üçün istifadə etdiyin bəndlərin nömrələrini "cited" sahəsində göstər (məsələn "101.1" və ya "150.1.4"). Parçalarda olmayan nömrə yazma.
- Parçalarda suala cavab vermək üçün əsas yoxdursa, "answerable": false yaz, "cited" boş olsun və cavab "{NO_ANSWER}" olsun.
- Cavabı təmiz Azərbaycan dilində yaz. Türkcə və ya ingiliscə söz işlətmə.
- Yalnız bir JSON obyekti qaytar, başqa heç nə yazma:
{{"answerable": true, "cited": ["..."], "answer": "..."}}"""


def format_user(question: str, context: list[dict]) -> str:
    parts = [f"[Parça {i}]\n{c['text']}" for i, c in enumerate(context, 1)]
    return "Mətn parçaları:\n\n" + "\n\n".join(parts) + f"\n\nSual: {question}"
