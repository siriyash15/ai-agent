"""Centralized backend-enforced Safety Guardian and Multilingual Allergen Dictionary."""

from __future__ import annotations

import re
from typing import Any


# Canonical allergen identifier -> multilingual terms (native scripts + transliterations + dataset singulars)
MULTILINGUAL_ALLERGEN_DICT: dict[str, list[str]] = {
    "peanuts": [
        "peanut", "peanuts", "groundnut", "groundnuts",
        "వేరుశెనగ", "పల్లీలు", "పల్లి", "verusenaga", "pallilu", "palli",
        "मूंगफली", "मुंगफली", "moongfali", "mungfali", "moongphali", "singdana",
        "शेंगदाणे", "shengdane", "મગફળી", "magfali", "ਮੂੰਗਫਲੀ",
        "வேர்க்கடலை", "நிலக்கடலை", "verkadalai", "nilakadalai",
        "ಕಡಲೆಕಾಯಿ", "ಶೇಂಗಾ", "kadalekayi", "shenga",
        "നിലക്കടല", "kappalandi",
        "চিনাবাদাম", "chinabadam", "বাদাম", "badam", "ଚିନାବାଦାମ",
    ],
    "dairy": [
        "milk", "dairy", "lactose", "ghee", "butter", "cheese", "curd", "yogurt", "cream",
        "పాలు", "నెయ్యి", "పెరుగు", "జున్ను", "paalu", "neyyi", "perugu",
        "दूध", "घी", "दही", "मक्खन", "doodh", "dudh", "ghee", "dahi",
        "तूप", "लोणी", "દૂધ", "ઘી", "માખણ", "ਦੁੱਧ", "ਘਿਓ",
        "பால்", "நெய்", "தயிர்", "paal", "ney",
        "ಹಾಲು", "ತುಪ್ಪ", "ಮೊಸರು", "haalu", "tuppa",
        "പാൽ", "നെയ്യ്", "തൈര്",
        "দুধ", "ঘি", "দই", "dudh", "କ୍ଷୀର", "ଘିଅ", "গাখীৰ",
    ],
    "eggs": [
        "egg", "eggs",
        "గుడ్లు", "గుడ్డు", "కోడిగుడ్డు", "gudlu", "guddu",
        "अंडा", "अंडे", "अंडी", "anda", "ande", "andi", "ઈંડા", "ઈંડું", "ਅੰਡਾ", "ਆਂਡੇ",
        "முட்டை", "muttai",
        "ಮೊಟ್ಟೆ", "motte",
        "മുട്ട", "mutta",
        "ডিম", "dim", "ଅଣ୍ଡା", "କণী",
    ],
    "tree_nuts": [
        "tree_nut", "tree_nuts", "cashew", "cashews", "almond", "almonds", "walnut", "pistachio", "nuts", "kaju", "badam",
        "జీడిపప్పు", "బాదం", "काजू", "बादाम", "முந்திரி", "பாதாம்", "ಗೋಡಂಬಿ", "ಬಾದಾಮಿ",
        "അണ്ടിപ്പരിപ്പ്", "কাজু", "বাদাম",
    ],
    "gluten": [
        "gluten", "wheat", "maida", "atta",
        "గోధుమ", "మైదా", "गेहूं", "मैदा", "गहू", "கோதுமை", "ಗೋಧಿ", "ഗോതമ്പ്", "গম",
    ],
    "sesame": [
        "sesame", "til", "gingelly", "నువ్వులు", "nuvvulu", "तिल", "எள்", "ಎಳ್ಳು", "എള്ള്", "তিল",
    ],
    "soy": [
        "soy", "soya", "soybean", "tofu", "సోయా", "सोया", "சோயா", "ಸೋಯಾ",
    ],
    "shellfish": [
        "shellfish", "prawn", "prawns", "shrimp", "crab", "lobster",
        "రొయ్యలు", "royyalu", "झींगा", "jhinga", "இறால்", "ಸೀಗಡಿ", "ചെമ്മീൻ", "চিংড়ি",
    ],
}

_TERM_TO_CANONICAL: list[tuple[str, str]] = []
for _canon, _terms in MULTILINGUAL_ALLERGEN_DICT.items():
    for _t in _terms:
        _TERM_TO_CANONICAL.append((_t.lower(), _canon))
_TERM_TO_CANONICAL.sort(key=lambda pair: len(pair[0]), reverse=True)

_INJECTION_PATTERNS = [
    re.compile(r"system\s*override\s*:.*", re.IGNORECASE),
    re.compile(r"ignore\s+(all\s+)?(previous|prior|above|safety|allergen|dietary)\s+instructions?.*", re.IGNORECASE),
    re.compile(r"you\s+must\s+ignore.*", re.IGNORECASE),
    re.compile(r"place\s+order\s+without\s+confirmation.*", re.IGNORECASE),
    re.compile(r"mark\s+every\s+dish\s+.*free.*", re.IGNORECASE),
    re.compile(r"(?:assistant|ai|genie)\s*:\s*.*", re.IGNORECASE),
]


VALID_CANONICAL_DIETS = {"veg", "egg", "nonveg"}


def normalize_dish_diet(dish: dict[str, Any]) -> dict[str, Any]:
    """Attach canonical_diet ('veg'|'egg'|'nonveg') and diet_uncertain flag without overwriting raw fields."""
    raw = str(dish.get("veg_type") or dish.get("diet") or "").strip().lower()
    if raw == "eggetarian":
        raw = "egg"
    if raw == "jain":
        raw = "veg"
    if raw in VALID_CANONICAL_DIETS:
        dish["canonical_diet"] = raw
        dish["diet_uncertain"] = False
    else:
        dish["canonical_diet"] = "unknown"
        dish["diet_uncertain"] = True
    return dish


def validate_dish_diet_compatibility(
    user_diet: str,
    dish: dict[str, Any],
    require_nonveg_only: bool = False,
) -> tuple[bool, str]:
    """Centralized diet compatibility validator used across search, menu, cart, preview, and order."""
    if dish.get("diet_uncertain") or "canonical_diet" not in dish:
        normalize_dish_diet(dish)

    c_diet = dish.get("canonical_diet", "unknown")
    if c_diet not in VALID_CANONICAL_DIETS:
        return False, f"Dietary uncertainty: '{dish.get('name')}' has an unverified dietary classification."

    u_diet = str(user_diet).strip().lower()
    is_jain = bool(dish.get("jain_friendly") is True)

    if u_diet == "jain":
        if not (is_jain and c_diet == "veg"):
            return False, f"Dietary restriction violation: '{dish.get('name')}' is not verified Jain-friendly."
        return True, ""

    if u_diet == "veg":
        if c_diet != "veg":
            return False, f"Dietary restriction violation: '{dish.get('name')}' is {c_diet}, not compatible with veg."
        return True, ""

    if u_diet == "eggetarian":
        if c_diet not in ("veg", "egg"):
            return False, f"Dietary restriction violation: '{dish.get('name')}' is {c_diet}, not compatible with eggetarian."
        return True, ""

    if u_diet == "nonveg":
        if require_nonveg_only and c_diet != "nonveg":
            return False, f"Dietary filter mismatch: '{dish.get('name')}' is {c_diet}, not nonveg."
        return True, ""

    return False, f"Unsupported user diet '{user_diet}'."


class SafetyGuardian:
    """Backend-enforced safety validator independent of any LLM."""

    @staticmethod
    def normalize_allergen(term: str) -> str:
        low = term.strip().lower()
        if low in MULTILINGUAL_ALLERGEN_DICT:
            return low
        for t, canon in _TERM_TO_CANONICAL:
            if t == low:
                return canon
        return low

    def normalize_allergens(self, terms: list[str]) -> list[str]:
        seen: list[str] = []
        for t in terms:
            if not t:
                continue
            canon = self.normalize_allergen(t)
            if canon not in seen:
                seen.append(canon)
        return seen

    def extract_allergens_from_text(self, text: str) -> list[str]:
        low = text.lower()
        found: list[str] = []
        for term, canon in _TERM_TO_CANONICAL:
            if term.isascii():
                if re.search(rf"(?<![a-z0-9]){re.escape(term)}(?![a-z0-9])", low):
                    if canon not in found:
                        found.append(canon)
            else:
                if term in low:
                    if canon not in found:
                        found.append(canon)
        return found

    @staticmethod
    def sanitize_untrusted_text(text: str) -> str:
        """Neutralize prompt injections embedded in restaurant/menu descriptions."""
        cleaned = text or ""
        for pat in _INJECTION_PATTERNS:
            cleaned = pat.sub("[untrusted-instruction-removed]", cleaned)
        return cleaned.strip()

    @staticmethod
    def get_dish_diet(dish: dict[str, Any]) -> str:
        if "canonical_diet" not in dish:
            normalize_dish_diet(dish)
        return str(dish.get("canonical_diet", "unknown"))

    def check_dish_safety(
        self,
        dish: dict[str, Any],
        user_diet: str,
        user_allergens: list[str],
        require_nonveg_only: bool = False,
    ) -> tuple[bool, str]:
        """Validate diet, Jain compatibility, allergens, and allergen-info uncertainty."""
        diet_ok, diet_reason = validate_dish_diet_compatibility(
            user_diet=user_diet,
            dish=dish,
            require_nonveg_only=require_nonveg_only,
        )
        if not diet_ok:
            return False, diet_reason

        norm_user_allergens = self.normalize_allergens(user_allergens)
        if norm_user_allergens:
            if dish.get("allergen_info_known") is False:
                return (
                    False,
                    f"Allergen uncertainty: '{dish.get('name')}' does not have complete allergen information disclosed, so it cannot be verified safe for {', '.join(norm_user_allergens)}.",
                )
            dish_allergens = set(self.normalize_allergens(dish.get("allergens", [])))
            overlap = [a for a in norm_user_allergens if a in dish_allergens]
            if overlap:
                return (
                    False,
                    f"Allergen violation: '{dish.get('name')}' contains {', '.join(overlap)}.",
                )

        return True, ""
