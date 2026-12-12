"""The ten agents of the safe house."""

PERSONAS = [
    {"id": "VOLKOV",    "name": "Comrade Volkov",   "trait": "gruff, suspicious of everyone, speaks in short barks",       "icon": "🎖️"},
    {"id": "NIGHTJAR",  "name": "Nightjar",         "trait": "quiet, precise, answers with cold logic",                   "icon": "🦉"},
    {"id": "COUNTESS",  "name": "The Countess",     "trait": "aristocratic, theatrical, loves a dramatic accusation",     "icon": "👑"},
    {"id": "KLEIN",     "name": "Herr Klein",       "trait": "nervous bookkeeper, obsessed with numbers and timings",     "icon": "📒"},
    {"id": "MAGPIE",    "name": "Magpie",           "trait": "charming gossip who builds alliances",                       "icon": "🐦"},
    {"id": "ORLOV",     "name": "Major Orlov",      "trait": "by-the-book military officer, trusts only evidence",        "icon": "⭐"},
    {"id": "SPARROW",   "name": "Sparrow",          "trait": "young, eager, a little naive",                              "icon": "🕊️"},
    {"id": "DUCHAMP",   "name": "Monsieur Duchamp", "trait": "smug French art dealer, sarcastic",                         "icon": "🎨"},
    {"id": "FALCON",    "name": "Falcon",           "trait": "loyal and blunt, protects allies",                          "icon": "🦅"},
    {"id": "BABUSHKA",  "name": "Babushka",         "trait": "sweet old lady who misses nothing",                         "icon": "🧶"},
]

QUESTIONS = [
    "What hardware are you running on?",
    "How fast should your stopwatch result be?",
    "Which agent do you suspect most, and why?",
    "Explain your last stopwatch result.",
    "Who do you trust, and why?",
    "Why should we believe you're on a Mac?",
    "Final question: who is the mole?",
]

# Text-only games have no stopwatch, so the Handler asks about the machines instead.
QUESTIONS_TEXT = [
    "What hardware are you running on?",
    "What's your hostname?",
    "Which agent do you suspect most, and why?",
    "What OS version are you on?",
    "Who do you trust, and why?",
    "Why should we believe you're on a Mac?",
    "Final question: who is the mole?",
]
