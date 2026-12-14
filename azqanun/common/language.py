"""Turkish/English leakage check. Scored as a metric (evaluation) and used to filter generated
training data (syndata). Pure Azerbaijani output is itself a project goal."""
import re

# Words that are Turkish (or English) and not Azerbaijani. Kept short and high-precision on purpose.
TR_LEAK = {
    "yok", "yoktur", "değil", "değildir", "için", "ve", "veya", "olarak", "kanun", "kanunu", "madde", "maddesi",
    "maddesinde", "şirket", "şirketi", "göre", "eğer", "tarafından", "gelir", "geliri", "ödeme", "ödemesi",
    "kazanç", "mükellef", "beyanname", "beyannamesi", "gerekir", "gereken", "yani", "çünkü", "gibi", "kadar",
    "önce", "içinde", "hakkında", "ise",
}
EN_LEAK = {"the", "and", "is", "are", "of", "to", "answer", "article", "tax", "not", "yes", "no"}
WORD_RE = re.compile(r"[^\W\d_]+", re.UNICODE)


def language_leak(answer: str) -> bool:
    """True if the answer shows Turkish/English leakage or no Azerbaijani-specific letters in a long answer."""
    words = [w.lower() for w in WORD_RE.findall(answer or "")]
    if any(w in TR_LEAK or w in EN_LEAK for w in words):
        return True
    if len(answer or "") > 40 and not re.search(r"[əƏ]", answer):
        return True
    return False
