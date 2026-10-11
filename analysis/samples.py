"""Hand-picked evaluation inputs for Part C (one per category the brief asks for).

All texts are written for this project or are in the public domain (Ghalib,
d. 1869). They are stored *un-normalised* exactly as a user might type them;
the analysis reports results both raw and after :func:`normalize.normalize`.
"""

SAMPLES: dict[str, str] = {
    "news": (
        "اسلام آباد: وفاقی حکومت نے آئندہ مالی سال کے بجٹ میں تعلیم اور صحت کے شعبوں کے لیے "
        "فنڈز میں نمایاں اضافے کا اعلان کیا ہے۔ وزیر خزانہ کے مطابق ترقیاتی منصوبوں پر کام "
        "اگلے ماہ سے شروع ہو جائے گا۔"
    ),
    "poetry": (
        "ہزاروں خواہشیں ایسی کہ ہر خواہش پہ دم نکلے\n"
        "بہت نکلے مرے ارمان لیکن پھر بھی کم نکلے"
    ),
    "urdu_with_english": (
        "کل میری team کی meeting تھی، manager نے project کی deadline extend کر دی "
        "لیکن client ابھی بھی feedback کا انتظار کر رہا ہے۔"
    ),
    "roman_urdu": (
        "Aap kaise hain? Main theek hoon, shukriya. Kal hum Lahore ja rahe hain, "
        "aap bhi saath chalein ge?"
    ),
    "numbers_and_dates": (
        "11 اکتوبر 2026 کو ڈالر کی قیمت 281.45 روپے رہی، جبکہ ۱۵ مارچ ۲۰۲۵ کو یہ ۲۷۹ روپے تھی۔ "
        "فون: 0300-1234567، وقت: 10:30 بجے۔"
    ),
    "diacritics": (
        "اَللّٰہُ اَکْبَرُ۔ عِلْم حَاصِل کَرْنَا ہَر مُسْلِمَان پَر فَرْض ہَے۔ "
        "مُحَمَّد نے کِتَاب پَڑھی۔"
    ),
    "personal_names": (
        "محمد علی جناح، علامہ محمد اقبال، فاطمہ جناح، بینظیر بھٹو، عبدالستار ایدھی، "
        "ملالہ یوسفزئی اور ارفع کریم رندھاوا پاکستان کی مشہور شخصیات ہیں۔"
    ),
}

#: Extra stress tests used to find inputs the tokenizer handles badly.
STRESS: dict[str, str] = {
    "arabic_codepoints": "كتاب اور كهانا يهاں ركها ہے",  # Arabic kaf/yeh/heh, not normalised
    "hindi_devanagari": "भारत की राजधानी नई दिल्ली है।",
    "emoji_chat": "زبردست!!! 😂😂🔥🔥 بہت مزہ آیا 👍👍",
    "english_code": "for i in range(10): print(f'value = {i * 2}')",
    "long_number": "پاکستان کی آبادی 241499431 افراد ہے اور شرح 2.55٪ ہے۔",
    "persian": "زبان فارسی یکی از زبان\u200cهای هندواروپایی است.",
    "url_email": "مزید معلومات کے لیے https://www.example.com/urdu/news?id=12345 دیکھیں",
    "spaced_compound": "خوب صورت، ذمہ دار، دل چسپ اور کم زور",
}
