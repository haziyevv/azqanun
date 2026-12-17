"""Azerbaijani text helpers: lowercasing, and the Turkish/English leakage check (scored as a metric in
evaluation, used to filter generated training data in syndata; pure Azerbaijani output is a project goal)."""
import re

# str.lower() is wrong for Azerbaijani: "İ" -> "i" + combining dot (2 chars), "I" -> "i" instead of "ı".
_AZ_UPPER_I = str.maketrans({"İ": "i", "I": "ı"})


def az_lower(text: str) -> str:
    """Lowercase Azerbaijani text: İ -> i and I -> ı first, then str.lower() for every other letter."""
    return text.translate(_AZ_UPPER_I).lower()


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
    # İ -> i first, so "İÇİN" reads as "için"; az_lower would also turn English "IS" into "ıs"
    words = [w.replace("İ", "i").lower() for w in WORD_RE.findall(answer or "")]
    if any(w in TR_LEAK or w in EN_LEAK for w in words):
        return True
    if len(answer or "") > 40 and not re.search(r"[əƏ]", answer):
        return True
    return False
