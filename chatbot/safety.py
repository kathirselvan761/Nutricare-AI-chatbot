
import re


EMERGENCY_PATTERNS = [
    r"\bsevere chest pain\b",
    r"\bchest pain\b",
    r"\bdifficulty breathing\b",
    r"\bshortness of breath\b",
    r"\bcan(?:not|'t) breathe\b",
    r"\bunconscious\b",
    r"\bloss of consciousness\b",
    r"\bsevere bleeding\b",
    r"\boverdose\b",
    r"\bsevere allergic reaction\b",
    r"\bface drooping\b",
    r"\bsudden weakness\b",
    r"\bslurred speech\b",
    r"\bsuicidal\b",
    r"\bkill myself\b",
    r"மார்பு வலி",
    r"நெஞ்சு வலி",
    r"மூச்சுத்திணறல்",
    r"மூச்சு விட முடியவில்லை",
    r"nenju vali",
    r"moochu vida mudiyala",
    r"chest pain iruku"
]


EMERGENCY_RESPONSE = (
    "If these symptoms are happening now, please "
    "seek emergency medical assistance immediately. "
    "Call 112 if you are in India, or your local "
    "emergency number elsewhere. Do not delay "
    "medical care or drive yourself if unsafe. "
    "NutriCare AI cannot provide emergency treatment."
)


def detect_emergency(message: str) -> bool:

    normalized = message.casefold().strip()

    return any(
        re.search(pattern, normalized)
        for pattern in EMERGENCY_PATTERNS
    )


def get_emergency_response() -> str:

    return EMERGENCY_RESPONSE
