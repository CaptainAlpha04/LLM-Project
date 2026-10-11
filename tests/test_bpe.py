"""Unit tests for :mod:`bpe`."""

import random

import pytest

from bpe import EOT, EOT_ID, GPT2_PATTERN, BPETokenizer

URDU_SAMPLE = (
    "پاکستان ایک خوبصورت ملک ہے۔ اس کے شمال میں بلند پہاڑ ہیں اور جنوب میں سمندر۔\n"
    "ا\u064fرد\u064fو پاکستان کی قومی زبان ہے، اور یہ دنیا بھر میں بولی جاتی ہے۔\n"
    "آج 11 اکتوبر 2026 کو لاہور میں بارش ہوئی۔ The match was great!\n"
    "کیا آپ نے کتاب پڑھی؟ ہاں، میں نے پڑھ لی ہے۔\n"
) * 3


@pytest.fixture(scope="module")
def small_tok():
    tok = BPETokenizer()
    tok.train(URDU_SAMPLE, vocab_size=400)
    return tok


# --------------------------------------------------------------------------- #
# Specification
# --------------------------------------------------------------------------- #
def test_untrained_vocab_layout():
    tok = BPETokenizer()
    assert tok.vocab_size == 257
    assert tok.vocab[0] == b"\x00" and tok.vocab[255] == b"\xff"
    assert tok.vocab[EOT_ID] == EOT.encode()


def test_urdu_letters_start_as_two_bytes():
    # The brief: the four-letter word کتاب starts as eight tokens.
    assert BPETokenizer().encode("کتاب") == list("کتاب".encode("utf-8"))
    assert len(BPETokenizer().encode("کتاب")) == 8


def test_exact_vocab_size(small_tok):
    assert small_tok.vocab_size == 400
    assert sorted(small_tok.merges.values()) == list(range(257, 400))


def test_special_token_never_split(small_tok):
    ids = small_tok.encode(f"ہے۔{EOT}پاکستان")
    assert ids.count(EOT_ID) == 1
    assert EOT_ID not in {i for pair in small_tok.merges for i in pair}


def test_special_token_can_be_disabled(small_tok):
    ids = small_tok.encode(EOT, allow_special=False)
    assert EOT_ID not in ids
    assert small_tok.decode(ids) == EOT


def test_tie_break_takes_greater_byte_pair():
    # Pre-tokens: "ab", " ab", " ba", " ba". Pairs (a,b), (b,a) and (" ",b)
    # all occur twice; the greatest as tuples of bytes is (b"b", b"a").
    for train in ("train", "train_reference"):
        tok = BPETokenizer()
        getattr(tok, train)("ab ab ba ba", vocab_size=258)
        (pair,) = tok.merges
        assert (tok.vocab[pair[0]], tok.vocab[pair[1]]) == (b"b", b"a")


def test_sanity_classic_example():
    # Classic BPE example; merges must be reproducible and identical in both
    # trainers.
    text = "aaabdaaabac"
    ref, fast = BPETokenizer(), BPETokenizer()
    ref.train_reference(text, vocab_size=260)
    fast.train(text, vocab_size=260)
    assert ref.merges == fast.merges
    assert [ref.vocab[i] for i in range(257, 260)] == [b"aa", b"aaa", b"aaab"]
    assert ref.decode(ref.encode(text)) == text


# --------------------------------------------------------------------------- #
# Pre-tokenisation
# --------------------------------------------------------------------------- #
def test_diacritics_do_not_split_words():
    word = "ا\u064fرد\u064fو"
    assert BPETokenizer().pretokenize(word) == [word]
    # ... whereas GPT-2's pattern cuts it into pieces (the brief's example).
    assert len(BPETokenizer(GPT2_PATTERN).pretokenize(word)) > 1


def test_zwnj_does_not_split_words():
    word = "گ\u200cہ"
    assert BPETokenizer().pretokenize(word) == [word]


def test_leading_space_belongs_to_next_word():
    assert BPETokenizer().pretokenize("میں نے") == ["میں", " نے"]


def test_numbers_split_into_digits():
    assert BPETokenizer().pretokenize("سال 2026") == ["سال", " 2", "0", "2", "6"]


# --------------------------------------------------------------------------- #
# Losslessness
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "text",
    [
        "",
        " ",
        "\n\n\n",
        "Hello, world! It's 3:45pm.",
        "🇵🇰🙂👩\u200d👩\u200d👧 emoji ZWJ sequences",
        "ا\u064fرد\u064fو  \t  mixed\r\nلائنیں",
        "\u200c\u200d\ufeffـ invisible",
        "\x00\x01 control chars �",
        "\ufdfa \ufefb presentation forms",
        f"one{EOT}two{EOT}",
        "<|endoftext",
    ],
)
def test_roundtrip(small_tok, text):
    assert small_tok.decode(small_tok.encode(text)) == text


def test_roundtrip_random_unicode(small_tok):
    rng = random.Random(0)
    for _ in range(200):
        n = rng.randint(0, 40)
        chars = []
        for _ in range(n):
            cp = rng.randint(0, 0x10FFFF)
            if 0xD800 <= cp <= 0xDFFF:  # lone surrogates are not valid text
                cp = 0x0627
            chars.append(chr(cp))
        s = "".join(chars)
        assert small_tok.decode(small_tok.encode(s)) == s


# --------------------------------------------------------------------------- #
# Fast trainer == reference trainer
# --------------------------------------------------------------------------- #
def _synthetic_corpus(seed: int, n_words: int) -> str:
    """Zipf-distributed pseudo-Urdu text: many ties and many distinct words,
    which exercises the heap's tie-breaking and lazy-deletion paths."""
    rng = random.Random(seed)
    letters = "ابپتٹثجچحخدڈذرڑزژسشصضطظعغفقکگلمنوہھءیے" + "\u064e\u064f\u0650"
    lexicon = ["".join(rng.choices(letters, k=rng.randint(1, 8))) for _ in range(800)]
    weights = [1 / (r + 1) for r in range(len(lexicon))]
    words = rng.choices(lexicon, weights=weights, k=n_words)
    lines = [" ".join(words[i : i + 12]) + rng.choice(["۔", "،", "؟", ""]) for i in range(0, n_words, 12)]
    return "\n".join(lines) + f"{EOT}2026 abc{EOT}"


@pytest.mark.parametrize("seed", [0, 1])
def test_fast_matches_reference(seed):
    text = _synthetic_corpus(seed, n_words=6000)
    ref, fast = BPETokenizer(), BPETokenizer()
    ref.train_reference(text, vocab_size=1200)
    fast.train(text, vocab_size=1200)
    assert list(ref.merges.items()) == list(fast.merges.items())


def test_encode_reproduces_training_segmentation(small_tok):
    # Encoding the training text should use learned tokens heavily.
    ids = small_tok.encode(URDU_SAMPLE)
    assert len(ids) < len(URDU_SAMPLE.encode("utf-8")) / 3


def test_too_small_corpus_raises():
    with pytest.raises(ValueError):
        BPETokenizer().train("ab", vocab_size=300)


# --------------------------------------------------------------------------- #
# Persistence
# --------------------------------------------------------------------------- #
def test_save_load_roundtrip(small_tok, tmp_path):
    path = tmp_path / "tok.json"
    small_tok.save(path)
    loaded = BPETokenizer.load(path)
    assert loaded.merges == small_tok.merges
    assert loaded.pattern == small_tok.pattern
    assert loaded.encode(URDU_SAMPLE) == small_tok.encode(URDU_SAMPLE)
    assert (tmp_path / "tok.vocab").exists()
