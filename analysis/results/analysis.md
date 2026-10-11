# Tokenizer analysis
## Q1: merges
| merge | left | right | token | valid_utf8 | rebuilds_letter |
|---|---|---|---|---|---|
| 1 | 0xd8 | 0xa7 | ا | True | True |
| 2 | 0xdb | 0x8c | ی | True | True |
| 3 | ␣ | 0xd8 | 0x20 d8 | False | False |
| 4 | 0xda | 0xa9 | ک | True | True |
| 5 | ␣ | 0xd9 | 0x20 d9 | False | False |
| 6 | 0xd8 | 0xb1 | ر | True | True |
| 7 | 0xd9 | 0x88 | و | True | True |
| 8 | 0xdb | 0x81 | ہ | True | True |
| 9 | 0xdb | 0x92 | ے | True | True |
| 10 | ␣ | ک | ␣ک | True | False |
| 11 | 0xd9 | 0x86 | ن | True | True |
| 12 | ا | 0xd8 | 0xd8 a7 d8 | False | False |
| 13 | 0xd9 | 0x84 | ل | True | True |
| 14 | 0xd9 | 0x85 | م | True | True |
| 15 | 0xda | 0xba | ں | True | True |
| 16 | 0x20 d9 | 0x85 | ␣م | True | False |
| 17 | ␣ | ا | ␣ا | True | False |
| 18 | 0xd8 | 0xaa | ت | True | True |
| 19 | ␣ | ہ | ␣ہ | True | False |
| 20 | ی | ں | یں | True | False |
| 21 | 0xd8 | 0xb3 | س | True | True |
| 22 | 0x20 d8 | 0xb3 | ␣س | True | False |
| 23 | 0xda | 0xbe | ھ | True | True |
| 24 | 0xd8 | 0xaf | د | True | True |
| 25 | 0x20 d8 | 0xa8 | ␣ب | True | False |
| 26 | 0xda | 0xaf | گ | True | True |
| 27 | ␣ک | ے | ␣کے | True | False |
| 28 | ␣ک | ی | ␣کی | True | False |
| 29 | و | ر | ور | True | False |
| 30 | 0x20 d9 | 0xbe | ␣پ | True | False |
| 31 | 0x20 d9 | 0x86 | ␣ن | True | False |
| 32 | 0x20 d8 | 0xaa | ␣ت | True | False |
| 33 | 0xd8 | 0xa8 | ب | True | True |
| 34 | ا | ن | ان | True | False |
| 35 | 0xdb | 0x94 | ۔ | True | True |
| 36 | ␣ | 0xd8 a7 d8 | 0x20 d8 a7 d8 | False | False |
| 37 | 0x20 d8 | 0xac | ␣ج | True | False |
| 38 | ا | ر | ار | True | False |
| 39 | 0x20 d8 | 0xaf | ␣د | True | False |
| 40 | ␣م | یں | ␣میں | True | False |
| 41 | 0xd9 | 0x82 | ق | True | True |
| 42 | 0xd9 | 0xb9 | ٹ | True | True |
| 43 | 0x20 d9 | 0x88 | ␣و | True | False |
| 44 | ␣ہ | ے | ␣ہے | True | False |
| 45 | 0xd9 | 0x81 | ف | True | True |
| 46 | ␣ک | ر | ␣کر | True | False |
| 47 | 0xd8 | 0xb9 | ع | True | True |
| 48 | و | ں | وں | True | False |
| 49 | 0xd9 | 0xbe | پ | True | True |
| 50 | ا | ل | ال | True | False |
| 5000 | ␣دان | ش | ␣دانش | True | False |
| 10000 | ␣اِ | ل | ␣اِل | True | False |
| 15000 | ائی | دہ | ائیدہ | True | False |
| 20000 | ␣توڑ | تے | ␣توڑتے | True | False |
| 25000 | ی | اب | یاب | True | False |
| 30000 | بہ | ادر | بہادر | True | False |
| 35000 | ␣الق | ص | ␣القص | True | False |
| 40000 | ␣سلو | واک | ␣سلوواک | True | False |
| 45000 | ␣دی | تاہوں | ␣دیتاہوں | True | False |

First merge rebuilding a 2-byte letter: **1**; 33 of the first 100 merges rebuild a letter.  
Tokens that are not valid UTF-8 on their own: **56** (0.11%).  
First whole word: **{'merge': 27, 'token': '␣کے'}**

### 20 longest tokens
| id | token | chars |
|---|---|---|
| 49115 | ␣cryptocurrencies | 17 |
| 45150 | ␣الْمُؤْمِنِیْنَ | 16 |
| 41422 | ................ | 16 |
| 36675 | ۔۔۔۔۔۔۔۔۔۔۔۔۔۔۔۔ | 16 |
| 47233 | ␣کشمیرمیڈیاسروس | 15 |
| 41203 | ␣الْمُؤْمِنِینَ | 15 |
| 35667 | ␣کاربوہائیڈریٹس | 15 |
| 27525 | ␣انسائیکلوپیڈیا | 15 |
| 14665 | ␣cryptocurrency | 15 |
| 46262 | ␣International | 14 |
| 44594 | ␣انٹرپرینیورشپ | 14 |
| 44413 | ␣لاہورہائیکورٹ | 14 |
| 43369 | ␣انانکارپوریٹڈ | 14 |
| 42227 | ␣غیرجانبدارانہ | 14 |
| 37620 | ␣پارلیمنٹیرینز | 14 |
| 35345 | ␣السَّمَاوَاتِ | 14 |
| 25110 | ␣کاربوہائیڈریٹ | 14 |
| 20608 | ␣خیبرپختونخواہ | 14 |
| 49959 | ␣پارلیمنٹرینز | 13 |
| 48746 | ␣إِبْرَاہِیمَ | 13 |

## Q2: comparison (normalised inputs)
| input | tokenizer | tokens | tokens_per_word | chars_per_token | bytes_per_token |
|---|---|---|---|---|---|
| test.txt | ours (urdu-bpe-50k) | 2936707 | 1.168 | 4.021 | 7.117 |
| test.txt | gpt2 | 15015372 | 5.971 | 0.787 | 1.392 |
| test.txt | cl100k_base | 10541029 | 4.192 | 1.120 | 1.983 |
| test.txt | o200k_base | 3993013 | 1.588 | 2.958 | 5.234 |
| news | ours (urdu-bpe-50k) | 44 | 1.073 | 4.386 | 7.841 |
| news | gpt2 | 242 | 5.902 | 0.798 | 1.426 |
| news | cl100k_base | 168 | 4.098 | 1.149 | 2.054 |
| news | o200k_base | 57 | 1.390 | 3.386 | 6.053 |
| poetry | ours (urdu-bpe-50k) | 19 | 1.056 | 4.316 | 7.737 |
| poetry | gpt2 | 110 | 6.111 | 0.745 | 1.336 |
| poetry | cl100k_base | 80 | 4.444 | 1.025 | 1.837 |
| poetry | o200k_base | 31 | 1.722 | 2.645 | 4.742 |
| urdu_with_english | ours (urdu-bpe-50k) | 40 | 1.667 | 3.075 | 4.250 |
| urdu_with_english | gpt2 | 95 | 3.958 | 1.295 | 1.789 |
| urdu_with_english | cl100k_base | 62 | 2.583 | 1.984 | 2.742 |
| urdu_with_english | o200k_base | 26 | 1.083 | 4.731 | 6.538 |
| roman_urdu | ours (urdu-bpe-50k) | 48 | 2.667 | 2.021 | 2.021 |
| roman_urdu | gpt2 | 39 | 2.167 | 2.487 | 2.487 |
| roman_urdu | cl100k_base | 38 | 2.111 | 2.553 | 2.553 |
| roman_urdu | o200k_base | 34 | 1.889 | 2.853 | 2.853 |
| numbers_and_dates | ours (urdu-bpe-50k) | 60 | 2.500 | 2.000 | 2.950 |
| numbers_and_dates | gpt2 | 117 | 4.875 | 1.026 | 1.513 |
| numbers_and_dates | cl100k_base | 95 | 3.958 | 1.263 | 1.863 |
| numbers_and_dates | o200k_base | 52 | 2.167 | 2.308 | 3.404 |
| diacritics | ours (urdu-bpe-50k) | 28 | 2.000 | 3.393 | 6.321 |
| diacritics | gpt2 | 116 | 8.286 | 0.819 | 1.526 |
| diacritics | cl100k_base | 93 | 6.643 | 1.022 | 1.903 |
| diacritics | o200k_base | 63 | 4.500 | 1.508 | 2.810 |
| personal_names | ours (urdu-bpe-50k) | 29 | 1.261 | 4.793 | 8.828 |
| personal_names | gpt2 | 174 | 7.565 | 0.799 | 1.471 |
| personal_names | cl100k_base | 117 | 5.087 | 1.188 | 2.188 |
| personal_names | o200k_base | 54 | 2.348 | 2.574 | 4.741 |

## Q3: hardest inputs for our tokenizer
| input | tokens_per_word | chars_per_token |
|---|---|---|
| hindi_devanagari | 6.333 | 0.763 |
| url_email | 5.500 | 2.091 |
| arabic_codepoints | 3.500 | 1.286 |
| emoji_chat | 3.000 | 1.611 |
| numbers_and_dates | 2.875 | 1.739 |
| english_code | 2.778 | 1.800 |
| roman_urdu | 2.667 | 2.021 |
| persian | 2.429 | 2.529 |

## Extras
```json
{
  "test_tokens": 2936730,
  "vocab_used_on_test": 44434,
  "vocab_unused_on_test": 5566,
  "merged_tokens_seen_fewer_than_5_times": 23622,
  "renyi_efficiency_alpha_2.5": 0.4433686630083719,
  "pretokens_per_word": {
    "gpt2_regex": 1.1320840897113076,
    "our_regex": 1.1247034022369269
  }
}
```
