"""Multilingual NLP pipeline: Language Detection, Normalization, Intent & Constraint Extraction."""

from __future__ import annotations

import re
from typing import Any, Optional

from .safety import SafetyGuardian

SUPPORTED_LANGUAGES: dict[str, str] = {
    "en": "English",
    "te": "Telugu",
    "hi": "Hindi",
    "ta": "Tamil",
    "kn": "Kannada",
    "ml": "Malayalam",
    "bn": "Bengali",
    "mr": "Marathi",
    "gu": "Gujarati",
    "pa": "Punjabi",
    "or": "Odia",
    "as": "Assamese",
    "te-en": "Telugu-English",
    "hi-en": "Hinglish",
    "ta-en": "Tamil-English",
    "kn-en": "Kannada-English",
}

# Unicode script block ranges for Indian languages
_SCRIPT_RANGES: list[tuple[str, int, int]] = [
    ("te", 0x0C00, 0x0C7F),  # Telugu
    ("ta", 0x0B80, 0x0BFF),  # Tamil
    ("kn", 0x0C80, 0x0CFF),  # Kannada
    ("ml", 0x0D00, 0x0D7F),  # Malayalam
    ("gu", 0x0A80, 0x0AFF),  # Gujarati
    ("pa", 0x0A00, 0x0A7F),  # Gurmukhi (Punjabi)
    ("or", 0x0B00, 0x0B7F),  # Odia
    ("bn", 0x0980, 0x09FF),  # Bengali / Assamese
    ("hi", 0x0900, 0x097F),  # Devanagari (Hindi / Marathi)
]

# Transliteration markers for code-mixed detection
_CODEMIX_MARKERS: dict[str, set[str]] = {
    "te-en": {"naaku", "naku", "kavali", "vaddu", "undakudadhu", "lopu", "chusthanu", "cheyyi", "konchem", "tisko", "pampu"},
    "hi-en": {"mujhe", "chahiye", "dikhao", "bina", "ke", "kuch", "khana", "karo", "bhejo", "nahi", "bhai", "kam", "teekha"},
    "ta-en": {"enakku", "venum", "vendam", "kudunga", "konjam", "saapadu", "kaaram"},
    "kn-en": {"nanage", "beku", "beda", "kodi", "oolle", "khara", "oota"},
}

# Indian script digits -> ASCII digits
_DIGIT_TRANS = str.maketrans(
    "०१२३४५६७८९"
    "౦౧౨౩౪౫౬౭౮౯"
    "௦௧௨௩௪௫௬௭௮௯"
    "೦೧೨೩೪೫೬೭೮೯"
    "൦൧൨൩൪൫൬൭൮൯"
    "০১২৩৪৫৬৭৮৯"
    "૦૧૨૩૪૫૬૭૮૯"
    "੦੧੨੩੪੫੬੭੮੯"
    "୦୧୨୩୪୫୬୭୮୯",
    "0123456789" * 9,
)

_DIET_KEYWORDS: list[tuple[str, str]] = [
    ("jain", "jain"), ("जैन", "jain"), ("జైన్", "jain"),
    ("eggetarian", "eggetarian"), ("eggiterian", "eggetarian"),
    ("nonveg", "nonveg"), ("non-veg", "nonveg"), ("chicken", "nonveg"), ("mutton", "nonveg"), ("fish", "nonveg"),
    ("చికెన్", "nonveg"), ("चिकन", "nonveg"),
    ("vegetarian", "veg"), ("veg", "veg"), ("వెజ్", "veg"), ("శాకాహార", "veg"),
    ("शाकाहारी", "veg"), ("சைவ", "veg"), ("ಸಸ್ಯಾಹಾರಿ", "veg"), ("വെജ്", "veg"),
    ("নিরামিষ", "veg"), ("શાકાહારી", "veg"), ("ਸ਼ਾਕਾਹਾਰੀ", "veg"), ("ଶାକାହାରୀ", "veg"), ("নিৰামিষ", "veg"),
]

_HIGH_SPICE_WORDS = [
    "spicy", "hot", "fiery", "స్పైసీ", "కారం", "కారంగా", "తీఖా", "तीखा", "तीखे", "तीखी", "चटपटा", "मसालेदार", "मिर्ची वाला",
    "teekha", "karam", "kaaram", "காரமான", "காரம்", "ಖಾರವಾದ", "ಖಾರ", "khara",
    "എരിവുള്ള", "ঝাল", "तिखट", "તીખું", "ਤਿੱਖਾ", "ରାଗ", "জ্বলা",
]

_MILD_SPICE_WORDS = [
    "less spicy", "less hot", "mildly spicy", "mild", "not spicy", "no spice", "low spice",
    "कम तीखा", "तीखा कम", "हल्का तीखा", "कम मसालेदार", "कम मिर्ची", "कमी तिखट",
    "காரம் இல்லாத", "కారం తక్కువ", "తక్కువ కారం", "konchem mild",
]

_FOOD_ITEM_MAP: dict[str, list[str]] = {
    "fried rice": ["fried rice", "फ्राइड राइस", "ఫ్రైడ్ రైస్"],
    "masala dosa": ["masala dosa", "मसाला डोसा", "మసాలా దోసె", "మసాలా దోశ", "మసాలా దోష"],
    "biryani": ["biryanis", "biriyanis", "biryani", "biriyani", "బిర్యానీ", "बिरयानी", "बिरयाणी", "பிரியாணி", "ಬಿರಿಯಾನಿ"],
    "pizza": ["pizzas", "pizza", "पिज़्ज़ा", "पिज्जा", "పిజ్జా"],
    "noodles": ["noodles", "noodle", "నూడుల్స్", "नूडल्स"],
    "dosa": ["dosas", "dosa", "దోసె", "దోశ", "దోష", "దోస", "దొస", "దొశ", "దొష", "ద చ", "डोसा", "दोषा", "दोसा", "दोश", "தோசை", "ದೋಸೆ"],
    "idli": ["idlis", "idli", "ఇడ్లీ", "इडली", "இட்லி", "ಇಡ್ಲಿ"],
    "paneer": ["paneer", "పనీర్", "पनीर", "பன்னீர்", "ಪನೀರ್"],
    "khichdi": ["khichdi", "కిచిడి", "खिचड़ी"],
    "thali": ["thalis", "thali", "థాలీ", "थाली"],
    "curry": ["curries", "curry", "కూర", "కరీ", "करी"],
    "pesarattu": ["pesarattu", "పెసరట్టు"],
    "rice": ["rice", "bath", "అన్నం", "चावल"],
}

_PROTEIN_MAP: dict[str, list[str]] = {
    "mutton": ["mutton", "lamb", "gosht", "मटन", "गोश्त", "మటన్"],
    "chicken": ["chicken", "चिकन", "చికెన్"],
    "egg": ["egg", "eggs", "अंडा", "अंडे", "గుడ్డు", "గుడ్లు"],
    "paneer": ["paneer", "पनीर", "పనీర్"],
    "prawn": ["prawn", "prawns", "झींगा", "రొయ్యలు"],
    "fish": ["fish", "मछली", "చేప"],
}

_NUMBER_WORDS: dict[str, int] = {
    "one": 1, "ek": 1, "oka": 1, "ఒకటి": 1, "ఒక": 1, "एक": 1,
    "two": 2, "do": 2, "rendu": 2, "eradu": 2, "రెండు": 2, "दो": 2,
    "three": 3, "teen": 3, "mudu": 3, "మూడు": 3, "तीन": 3,
    "four": 4, "char": 4, "nalugu": 4,
}


class MultilingualProcessor:
    """Language-independent NLP pipeline for Genie."""

    def __init__(self) -> None:
        self.safety = SafetyGuardian()

    def detect_language(self, text: str) -> str:
        counts: dict[str, int] = {}
        for ch in text:
            cp = ord(ch)
            for lang, start, end in _SCRIPT_RANGES:
                if start <= cp <= end:
                    counts[lang] = counts.get(lang, 0) + 1
                    break

        if counts:
            # Distinguish Bengali vs Assamese by Assamese-specific chars ৰ (0x09F0), ৱ (0x09F1)
            if "bn" in counts and ("\u09f0" in text or "\u09f1" in text):
                return "as"
            # Distinguish Hindi vs Marathi by Marathi-specific ळ (0x0933) or common Marathi words
            if "hi" in counts and ("\u0933" in text or any(w in text for w in ("मला", "हवे", "आहे", "रुपयांच्या"))):
                return "mr"
            return max(counts.items(), key=lambda x: x[1])[0]

        # Latin script: check code-mixed markers
        tokens = set(re.findall(r"[a-z]+", text.lower()))
        for cm_lang, markers in _CODEMIX_MARKERS.items():
            if tokens & markers:
                return cm_lang

        return "en"

    @staticmethod
    def normalize_text(text: str) -> str:
        return re.sub(r"\s+", " ", text.translate(_DIGIT_TRANS)).strip()

    def extract(self, text: str, explicit_language: Optional[str] = None) -> dict[str, Any]:
        norm = self.normalize_text(text)
        detected = self.detect_language(norm)
        lang = explicit_language if (explicit_language and explicit_language != "auto") else detected
        low = norm.lower()

        # 1. Intent extraction (check add/remove BEFORE view_cart so "add ... to cart" isn't hijacked!)
        intent = "search_and_order"
        if any(k in low or k in norm for k in ("cancel order", "cancel my order", "ఆర్డర్ క్యాన్సిల్", "ऑर्डर कैंसिल", "ऑर्डर रद्द")) or re.search(r"\bcancel\b.*\bord_[a-f0-9]+\b", low):
            intent = "cancel_order"
        elif any(k in low or k in norm for k in ("track order", "track my order", "order status", "where is my order", "ఆర్డర్ స్టేటస్", "ऑर्डर ट्रैक", "ऑर्डर स्टेटस")) or re.search(r"\btrack\b.*\bord_[a-f0-9]+\b", low):
            intent = "track_order"
        elif any(k in low or k in norm for k in ("show menu", "view menu", "see menu", "get menu", "check menu", "menu of", "menu for", "मेनू", "మెనూ")) or re.search(r"\bmenu\b", low):
            intent = "get_menu"
        elif any(k in low for k in ("preview order", "preview my order", "order preview", "ప్రివ్యూ")):
            intent = "preview_order"
        elif any(k in low for k in ("confirm order", "place order", "place my order", "yes confirm", "ఆర్డర్ చేయి", "ऑर्डर करो", "हाँ कन्फर्म")):
            intent = "place_order"
        elif any(
            k in low or k in norm
            for k in (
                "clear cart", "clear my cart", "empty cart", "empty my cart",
                "కార్ట్ ఖాళీ", "కార్ట్ క్లియర్",
                "कार्ट खाली", "कार्ट साफ", "कार्ट साफ़", "कार्ट क्लियर",
                "सब हटा दो", "सब हटा दीजिए", "सारा कार्ट खाली",
                "cart khali", "cart saaf",
            )
        ):
            intent = "clear_cart"
        elif re.search(r"\b(?:remove|delete|reduce|decrease)\b", low) or any(
            k in norm or k in low
            for k in (
                "తీసేయండి", "తీసేయ్", "తీసివేయండి", "తొలగించండి", "తగ్గించండి", "తక్కువ చేయండి",
                "హటావో", "हटा", "कम कर", "कम करो", "कम कीजिए", "निकाल दो", "निकाल दीजिए", "निकालो",
                "घटा दो", "घटा दीजिए", "घटाओ", "माइनस",
                "hatao", "hata do", "kam karo", "nikal do",
            )
        ):
            intent = "remove_from_cart"
        elif (
            any(
                k in low or k in norm
                for k in (
                    "add ", "make it ", "one more", "increase quantity", "set quantity", "change quantity",
                    "యాడ్", "ఇంకోటి", "మరొకటి", "పెంచండి",
                    "जोड़", "और एक", "एक और", "बढ़ा", "डाल दो", "डाल दीजिए",
                    "aur ek", "ek aur", "badhao",
                    "karo", "cheyyi", "சேர்க்க",
                )
            )
            or re.search(r"\badd\b", low)
            or re.search(r"(?:इसे|इसको|यह|उसको)\s+(?:\d+|एक|दो|तीन|चार)\s+कर\s+(?:दो|दीजिए)", norm)
        ):
            intent = "add_or_update_cart"
        elif low.strip() in ("yes", "yeah", "yep", "ok", "okay", "haan", "हां", "అవును", "avunu"):
            intent = "confirm_pending"
        elif (
            re.search(r"\b(?:view|show|check|open|what'?s\s+in|whats\s+in)\s+(?:me\s+)?(?:the\s+|my\s+)?cart\b", low)
            or ("कार्ट" in norm and any(k in norm for k in ("दिखा", "बता", "देख", "क्या है", "क्या-क्या", "कितना", "टोटल", "बिल")))
            or any(
                k in low or k in norm
                for k in (
                    "what's my total", "whats my total", "my total",
                    "कार्ट दिखाओ", "कार्ट दिखा", "కార్ట్ చూపించు", "కార్ట్ చూపండి",
                )
            )
            or low.strip() == "cart"
        ):
            intent = "view_cart"

        # 2. Diet extraction
        diet: Optional[str] = None
        for kw, d_val in _DIET_KEYWORDS:
            if kw.isascii():
                if re.search(rf"(?<![a-z0-9]){re.escape(kw)}(?![a-z0-9])", low):
                    diet = d_val
                    break
            elif kw in norm:
                diet = d_val
                break

        # 3. Spice level extraction (check mild/less spicy before high spicy!)
        spice_level: Optional[str] = None
        if any(w in low or w in norm for w in _MILD_SPICE_WORDS):
            spice_level = "mild"
        elif any(w in low or w in norm for w in _HIGH_SPICE_WORDS):
            spice_level = "high"

        # 4. Budget extraction
        budget: Optional[int] = None
        budget_match = re.search(
            r"(?:₹|rs\.?|inr|rupees|రुपये|रुपए|రూపాయలు|లోపు|के अंदर|க்குள்|ಒಳಗೆ|താഴെ|টাকার মধ্যে|रुपयांच्या|ની અંદર|ਰੁਪਏ|ଟଙ୍କା|টকাৰ|under|below|within|lopu)\s*(\d{2,5})"
            r"|(\d{2,5})\s*(?:₹|rs\.?|inr|rupees|रुपये|रुपए|రూపాయలు|లోపు|के अंदर|க்குள்|ಒಳಗೆ|താഴെ|টাকার|रुपयांच्या|ની અંદર|ਰੁਪਏ|ଟଙ୍କା|টকাৰ|lopu)",
            low,
        )
        if budget_match:
            val = budget_match.group(1) or budget_match.group(2)
            budget = int(val)

        # 5. Delivery time constraint
        max_delivery_minutes: Optional[int] = None
        time_match = re.search(r"(\d{1,3})\s*(?:min|mins|minutes|मिनट|నిమిషాల్లో|నిమిషాలు)", low)
        if time_match:
            max_delivery_minutes = int(time_match.group(1))

        # 6. Quantity extraction
        quantity: Optional[int] = None
        is_absolute_quantity = False
        qty_match = re.search(r"(?:make it|increase quantity to|set quantity to|change quantity to|to|add)\s+(\d+|one|two|three|four)", low)
        if qty_match:
            tok = qty_match.group(1)
            quantity = int(tok) if tok.isdigit() else _NUMBER_WORDS.get(tok)
            if any(p in low for p in ("make it", "increase quantity to", "set quantity to", "change quantity to")):
                is_absolute_quantity = True
        elif "one more" in low:
            quantity = 1
        else:
            # Leading or item-preceding digit not part of budget/time
            for m in re.finditer(r"\b(\d{1,2})\b", low):
                num = int(m.group(1))
                if num != budget and num != max_delivery_minutes and 1 <= num <= 20:
                    quantity = num
                    break
            if quantity is None:
                for w, num in _NUMBER_WORDS.items():
                    if w == "दो":
                        if not re.search(r"(?:^|\s)दो(?:\s|$)", norm) or any(v in norm for v in ("जोड़ दो", "कर दो", "दे दो", "दिखा दो")):
                            continue
                        quantity = num
                        break
                    if re.search(rf"\b{re.escape(w)}\b", low) if w.isascii() else (w in norm):
                        quantity = num
                        break

        # 7. Excluded allergens (only extract when an exclusion/allergy cue is present!)
        exclusion_cues = (
            "without", "no ", "avoid", "allergic", "allergy", "free", "exclude",
            "వద్దు", "లేని", "undakudadhu", "vaddu", "lenidi",
            "के बिना", "बिना", "bina", "nahi", "mat", "रहें",
            "beda", "இல்லாத", "vendam", "illatha", "छोड़कर",
        )
        excluded_allergens: list[str] = []
        if any(cue in low or cue in norm for cue in exclusion_cues):
            excluded_allergens = self.safety.extract_allergens_from_text(norm)

        # 8. Protein, food category, and composite food_item
        protein: Optional[str] = None
        for p_canon, p_vars in _PROTEIN_MAP.items():
            for pv in p_vars:
                if (pv.isascii() and re.search(rf"\b{re.escape(pv)}\b", low)) or (not pv.isascii() and pv in norm):
                    protein = p_canon
                    break
            if protein:
                break

        food_category: Optional[str] = None
        for canon_food, variants in _FOOD_ITEM_MAP.items():
            for v in variants:
                if (v.isascii() and re.search(rf"\b{re.escape(v)}\b", low)) or (not v.isascii() and v in norm):
                    food_category = canon_food
                    break
            if food_category:
                break

        food_item: Optional[str] = None
        if protein and food_category and protein != food_category:
            food_item = f"{protein} {food_category}"
        elif food_category:
            food_item = food_category
        elif protein:
            food_item = protein

        # Infer diet from protein if not explicitly stated
        if not diet and protein:
            if protein in ("mutton", "chicken", "prawn", "fish"):
                diet = "nonveg"
            elif protein == "egg":
                diet = "eggetarian"
            elif protein == "paneer":
                diet = "veg"

        # 9. Context flags
        same_restaurant = any(k in low for k in ("same restaurant", "असी रेस्टोरेंट", "అదే రెస్టారెంట్"))
        is_refinement = bool(
            same_restaurant
            or any(
                k in low
                for k in (
                    "less spicy",
                    "more spicy",
                    "something milder",
                    "make it mild",
                    "change to less spicy",
                    "తక్కువ కారం",
                    "कम तीखा",
                )
            )
        )

        constraints: dict[str, Any] = {"language": lang}
        if diet:
            constraints["diet"] = diet
        if budget is not None:
            constraints["budget"] = budget
        if spice_level:
            constraints["spice_level"] = spice_level
        if excluded_allergens:
            constraints["excluded_allergens"] = excluded_allergens
        if food_item:
            constraints["food_item"] = food_item
        if food_category:
            constraints["food_category"] = food_category
        if protein:
            constraints["protein"] = protein
        if quantity is not None:
            constraints["quantity"] = quantity
        if max_delivery_minutes is not None:
            constraints["max_delivery_minutes"] = max_delivery_minutes
        if same_restaurant:
            constraints["same_restaurant"] = True

        return {
            "detected_language": detected,
            "response_language": lang,
            "normalized_text": norm,
            "intent": intent,
            "is_refinement": is_refinement,
            "is_absolute_quantity": is_absolute_quantity,
            "constraints": constraints,
        }


class ResponseLocalizer:
    """Generates natural, language-preserving responses without altering DB identifiers."""

    TEMPLATES: dict[str, dict[str, str]] = {
        "en": {
            "found": "Here are safe {diet} options{budget_str}: {items}. Would you like me to add one to your cart?",
            "no_results": "I couldn't find safe matching dishes under those constraints. Try adjusting your budget or spice level.",
            "added": "Added {qty}x {dish} from {rest} to your cart. Subtotal: ₹{subtotal}.",
            "cart_empty": "Your cart is currently empty.",
            "cart_summary": "Your cart has {items} from {rest}. Total: ₹{total}. Say 'preview order' when ready!",
            "preview": "Order preview ready! Total: ₹{total}, ETA: {eta} mins. Confirmation ID: {cid}. Say 'confirm order' to place it.",
            "high_value": "This order is ₹{total} (above ₹2,000). Please confirm explicitly to proceed.",
            "placed": "Order placed! ID: {oid}, Status: {status}, ETA: {eta} mins.",
            "tracked": "Order {oid} is currently {status} (ETA: {eta} mins).",
            "cancelled": "Order {oid} has been cancelled.",
            "error": "Sorry, I couldn't complete that: {err}",
        },
        "te": {
            "found": "మీ కోసం సురక్షితమైన {diet} ఆప్షన్లు{budget_str}: {items}. వీటిలో ఏదైనా కార్ట్‌లో యాడ్ చేయమంటారా?",
            "no_results": "ఈ నిబంధనలకు సరిపోయే సురక్షితమైన వంటకాలు దొరకలేదు. బడ్జెట్ లేదా కారం స్థాయి మార్చి చూడండి.",
            "added": "{rest} నుండి {qty}x {dish} కార్ట్‌లో యాడ్ చేశాను. మొత్తం: ₹{subtotal}.",
            "cart_empty": "మీ కార్ట్ ప్రస్తుతం ఖాళీగా ఉంది.",
            "cart_summary": "మీ కార్ట్‌లో {rest} నుండి {items} ఉన్నాయి. మొత్తం: ₹{total}. ఆర్డర్ చేయడానికి 'preview order' అని చెప్పండి.",
            "preview": "ఆర్డర్ ప్రివ్యూ సిద్ధంగా ఉంది! మొత్తం: ₹{total}, ETA: {eta} నిమిషాలు. Confirmation ID: {cid}. ఆర్డర్ పెట్టడానికి 'confirm order' అని చెప్పండి.",
            "high_value": "ఈ ఆర్డర్ మొత్తం ₹{total} (₹2,000 కంటే ఎక్కువ). దయచేసి మళ్ళీ నిర్ధారించండి.",
            "placed": "ఆర్డర్ పూర్తయింది! ID: {oid}, స్థితి: {status}, ETA: {eta} నిమిషాలు.",
            "tracked": "ఆర్డర్ {oid} ప్రస్తుతం {status} స్థితిలో ఉంది (ETA: {eta} నిమిషాలు).",
            "cancelled": "ఆర్డర్ {oid} రద్దు చేయబడింది.",
            "error": "క్షమించండి, అది సాధ్యం కాలేదు: {err}",
        },
        "te-en": {
            "found": "Sure! Meeku safe {diet} options{budget_str} chusthunnanu: {items}. Cart lo add cheyyamantara?",
            "no_results": "Ee constraints tho safe dishes dorakaledu. Konchem budget or spice level change chesi chudandi.",
            "added": "{rest} nundi {qty}x {dish} cart lo add chesanu. Subtotal: ₹{subtotal}.",
            "cart_empty": "Mee cart ipdu empty ga undi.",
            "cart_summary": "Mee cart lo {rest} nundi {items} unnai. Total: ₹{total}. Ready aithe 'preview order' cheppandi!",
            "preview": "Order preview ready! Total: ₹{total}, ETA: {eta} mins. Confirmation ID: {cid}. Place cheyadaniki 'confirm order' cheppandi.",
            "high_value": "Ee order ₹{total} (₹2,000 paina undi). Please malli confirm cheyyandi.",
            "placed": "Order place ayyindi! ID: {oid}, Status: {status}, ETA: {eta} mins.",
            "tracked": "Order {oid} ipdu {status} lo undi (ETA: {eta} mins).",
            "cancelled": "Order {oid} cancel chesamu.",
            "error": "Sorry, adhi avvaledu: {err}",
        },
        "hi": {
            "found": "आपके लिए सुरक्षित {diet} विकल्प{budget_str}: {items}। क्या मैं इनमें से कुछ कार्ट में जोड़ दूँ?",
            "no_results": "इन शर्तों के साथ कोई सुरक्षित व्यंजन नहीं मिला। कृपया बजट या तीखापन बदलकर देखें।",
            "added": "{rest} से {qty}x {dish} कार्ट में जोड़ दिया गया है। उप-योग: ₹{subtotal}।",
            "cart_empty": "आपका कार्ट अभी खाली है।",
            "cart_summary": "आपके कार्ट में {rest} से {items} हैं। कुल: ₹{total}। आगे बढ़ने के लिए 'preview order' कहें।",
            "preview": "ऑर्डर प्रीव्यू तैयार है! कुल: ₹{total}, समय: {eta} मिनट। Confirmation ID: {cid}। ऑर्डर करने के लिए 'confirm order' कहें।",
            "high_value": "यह ऑर्डर ₹{total} का है (₹2,000 से अधिक)। कृपया स्पष्ट रूप से पुष्टि करें।",
            "placed": "ऑर्डर हो गया! ID: {oid}, स्थिति: {status}, समय: {eta} मिनट।",
            "tracked": "ऑर्डर {oid} अभी {status} है (समय: {eta} मिनट)।",
            "cancelled": "ऑर्डर {oid} रद्द कर दिया गया है।",
            "error": "माफ़ कीजिए, यह पूरा नहीं हो सका: {err}",
        },
        "hi-en": {
            "found": "Bilkul! Aapke liye safe {diet} options{budget_str} ye rahe: {items}. Cart mein add kar doon?",
            "no_results": "Is filter mein koi safe dish nahi mili. Budget ya spice level thoda adjust karke dekhein.",
            "added": "{rest} se {qty}x {dish} cart mein add kar diya hai. Subtotal: ₹{subtotal}.",
            "cart_empty": "Aapka cart abhi empty hai.",
            "cart_summary": "Aapke cart mein {rest} se {items} hain. Total: ₹{total}. Ready ho toh 'preview order' bolein!",
            "preview": "Order preview ready hai! Total: ₹{total}, ETA: {eta} mins. Confirmation ID: {cid}. Place karne ke liye 'confirm order' bolein.",
            "high_value": "Ye order ₹{total} ka hai (₹2,000 se zyada). Please dobara confirm karein.",
            "placed": "Order place ho gaya! ID: {oid}, Status: {status}, ETA: {eta} mins.",
            "tracked": "Order {oid} abhi {status} hai (ETA: {eta} mins).",
            "cancelled": "Order {oid} cancel ho gaya hai.",
            "error": "Sorry, ye nahi ho paya: {err}",
        },
        "ta": {
            "found": "உங்களுக்கான பாதுகாப்பான {diet} உணவுகள்{budget_str}: {items}. கார்ட்டில் சேர்க்கட்டுமா?",
            "no_results": "இந்த நிபந்தனைகளுக்கு பாதுகாப்பான உணவுகள் கிடைக்கவில்லை.",
            "added": "{rest} இலிருந்து {qty}x {dish} கார்ட்டில் சேர்க்கப்பட்டது. மொத்தம்: ₹{subtotal}.",
            "cart_empty": "உங்கள் கார்ட் காலியாக உள்ளது.",
            "cart_summary": "உங்கள் கார்ட்டில் {items} உள்ளன. மொத்தம்: ₹{total}.",
            "preview": "ஆர்டர் முன்னோட்டம் தயார்! மொத்தம்: ₹{total}, நேரம்: {eta} நிமிடங்கள். Confirmation ID: {cid}.",
            "high_value": "இந்த ஆர்டர் ₹{total} (₹2,000-க்கு மேல்). உறுதிப்படுத்தவும்.",
            "placed": "ஆர்டர் செய்யப்பட்டது! ID: {oid}, நிலை: {status}.",
            "tracked": "ஆர்டர் {oid} நிலை: {status} ({eta} நிமிடங்கள்).",
            "cancelled": "ஆர்டர் {oid} ரத்து செய்யப்பட்டது.",
            "error": "மன்னிக்கவும்: {err}",
        },
        "kn": {
            "found": "ನಿಮಗಾಗಿ ಸುರಕ್ಷಿತ {diet} ಆಯ್ಕೆಗಳು{budget_str}: {items}. ಕಾರ್ಟ್‌ಗೆ ಸೇರಿಸಲೇ?",
            "no_results": "ಈ ಶರತ್ತುಗಳಿಗೆ ಸುರಕ್ಷಿತ ಆಹಾರ ಸಿಗಲಿಲ್ಲ.",
            "added": "{rest} ನಿಂದ {qty}x {dish} ಕಾರ್ಟ್‌ಗೆ ಸೇರಿಸಲಾಗಿದೆ. ಒಟ್ಟು: ₹{subtotal}.",
            "cart_empty": "ನಿಮ್ಮ ಕಾರ್ಟ್ ಖಾಲಿಯಾಗಿದೆ.",
            "cart_summary": "ನಿಮ್ಮ ಕಾರ್ಟ್‌ನಲ್ಲಿ {items} ಇವೆ. ಒಟ್ಟು: ₹{total}.",
            "preview": "ಆರ್ಡರ್ ಪ್ರಿವ್ಯೂ ಸಿದ್ಧವಾಗಿದೆ! ಒಟ್ಟು: ₹{total}, ETA: {eta} ನಿಮಿಷಗಳು. Confirmation ID: {cid}.",
            "high_value": "ಈ ಆರ್ಡರ್ ₹{total} (₹2,000 ಕ್ಕಿಂತ ಹೆಚ್ಚು). ದಯವಿಟ್ಟು ಖಚಿತಪಡಿಸಿ.",
            "placed": "ಆರ್ಡರ್ ಆಗಿದೆ! ID: {oid}, ಸ್ಥಿತಿ: {status}.",
            "tracked": "ಆರ್ಡರ್ {oid} ಸ್ಥಿತಿ: {status}.",
            "cancelled": "ಆರ್ಡರ್ {oid} ರದ್ದುಗೊಳಿಸಲಾಗಿದೆ.",
            "error": "ಕ್ಷಮಿಸಿ: {err}",
        },
    }

    def format(self, lang: str, key: str, **kwargs: Any) -> str:
        # Fallback to base language or English while keeping Indian-script UX
        table = self.TEMPLATES.get(lang) or self.TEMPLATES.get(lang.split("-")[0]) or self.TEMPLATES["en"]
        template = table.get(key, self.TEMPLATES["en"][key])
        return template.format(**kwargs)
