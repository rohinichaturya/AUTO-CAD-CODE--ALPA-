import json
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from deep_translator import GoogleTranslator

# All supported languages (100+ codes)
LANGUAGES = {
    'afrikaans': 'af', 'albanian': 'sq', 'amharic': 'am', 'arabic': 'ar',
    'armenian': 'hy', 'assamese': 'as', 'aymara': 'ay', 'azerbaijani': 'az',
    'bambara': 'bm', 'basque': 'eu', 'belarusian': 'be', 'bengali': 'bn',
    'bhojpuri': 'bho', 'bosnian': 'bs', 'bulgarian': 'bg', 'catalan': 'ca',
    'cebuano': 'ceb', 'chinese (simplified)': 'zh-CN',
    'chinese (traditional)': 'zh-TW', 'corsican': 'co', 'croatian': 'hr',
    'czech': 'cs', 'danish': 'da', 'dutch': 'nl', 'english': 'en',
    'esperanto': 'eo', 'estonian': 'et', 'filipino': 'tl', 'finnish': 'fi',
    'french': 'fr', 'georgian': 'ka', 'german': 'de', 'greek': 'el',
    'gujarati': 'gu', 'haitian creole': 'ht', 'hausa': 'ha', 'hebrew': 'iw',
    'hindi': 'hi', 'hmong': 'hmn', 'hungarian': 'hu', 'icelandic': 'is',
    'igbo': 'ig', 'indonesian': 'id', 'irish': 'ga', 'italian': 'it',
    'japanese': 'ja', 'javanese': 'jw', 'kannada': 'kn', 'kazakh': 'kk',
    'khmer': 'km', 'korean': 'ko', 'kurdish (kurmanji)': 'ku',
    'kyrgyz': 'ky', 'lao': 'lo', 'latin': 'la', 'latvian': 'lv',
    'lithuanian': 'lt', 'luxembourgish': 'lb', 'macedonian': 'mk',
    'malagasy': 'mg', 'malay': 'ms', 'malayalam': 'ml', 'maltese': 'mt',
    'maori': 'mi', 'marathi': 'mr', 'mongolian': 'mn', 'myanmar': 'my',
    'nepali': 'ne', 'norwegian': 'no', 'odia': 'or', 'pashto': 'ps',
    'persian': 'fa', 'polish': 'pl', 'portuguese': 'pt', 'punjabi': 'pa',
    'romanian': 'ro', 'russian': 'ru', 'samoan': 'sm', 'sanskrit': 'sa',
    'serbian': 'sr', 'sesotho': 'st', 'shona': 'sn', 'sindhi': 'sd',
    'sinhala': 'si', 'slovak': 'sk', 'slovenian': 'sl', 'somali': 'so',
    'spanish': 'es', 'sundanese': 'su', 'swahili': 'sw', 'swedish': 'sv',
    'tajik': 'tg', 'tamil': 'ta', 'tatar': 'tt', 'telugu': 'te',
    'thai': 'th', 'turkish': 'tr', 'ukrainian': 'uk', 'urdu': 'ur',
    'uzbek': 'uz', 'vietnamese': 'vi', 'welsh': 'cy', 'xhosa': 'xh',
    'yiddish': 'yi', 'yoruba': 'yo', 'zulu': 'zu'
}

def load_faqs(path="faqs.json"):
    """Load FAQ questions and answers from a JSON file."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    qs = [x["question"] for x in data]
    ans = [x["answer"] for x in data]
    return qs, ans

def main():
    print("="*70)
    print(" 🌍 Multilingual FAQ Chatbot – 100+ Languages Supported ")
    print("="*70)
    print(f"Number of supported languages: {len(LANGUAGES)}")

    # Show available languages (first 50 for readability)
    print("\nAvailable languages:")
    for lang, code in list(LANGUAGES.items())[:50]:
        print(f"{lang} ({code})")
    print("...and many more!\n")

    # Ask user for language choice
    tgt = input("Choose your language code (default = en): ").strip() or "en"
    if tgt not in LANGUAGES.values():
        print("❌ Invalid language code. Defaulting to English.")
        tgt = "en"

    # Load FAQs
    qs, ans = load_faqs("faqs.json")

    # TF-IDF vectorizer
    print(f"⚡ Computing TF-IDF matrix for {len(qs)} FAQs. Please wait...")
    vec = TfidfVectorizer(stop_words="english")
    X = vec.fit_transform(qs)
    print("✅ TF-IDF matrix computed and cached.\n")

    print(f"✅ Chatbot ready in language: {tgt.upper()} • Ctrl+C to exit.\n")

    try:
        while True:
            q = input("You: ").strip()
            if not q:
                continue

            # Translate user input to English
            q_en = GoogleTranslator(source=tgt, target="en").translate(q)

            # Find best matching FAQ
            s = cosine_similarity(vec.transform([q_en]), X)[0]
            i = int(s.argmax())
            best_ans = ans[i]

            # Translate answer back to target language
            ans_translated = GoogleTranslator(source="en", target=tgt).translate(best_ans)
            print(f"Bot: {ans_translated}\n")

    except KeyboardInterrupt:
        print("\n👋 Bye!")

if __name__ == "__main__":
    main()
