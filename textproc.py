"""Turn a Reddit post into a list of comparable words."""
import html
import re

from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import TweetTokenizer

# Stand-ins for links and mentions. The brackets keep them apart from the
# ordinary words "url", "user" and "subreddit".
URL, USER, SUBREDDIT = '<url>', '<user>', '<subreddit>'
PLACEHOLDERS = {URL, USER, SUBREDDIT}

SHORT_WORDS = {'ai', 'ml', 'cs', 'ds', 'ui', 'ux', 'os', 'db', 'js', 'go',
               'tv', 'us', 'eu', 'uk', 'oa'}
EXTRA_STOPWORDS = set(
    'would could should might must shall will like really think know want '
    'need say said get got make made take took come came went going thing '
    'way lot use also one two first last just even back still much many '
    'well yes yeah'.split())

_URL = re.compile(r'https?://\S+|www\.\S+')
# "/u/name" or "u/name", but not the end of "cpu/gpu" or "your/mine".
_MENTION = re.compile(r'(?<![\w/])/?u/[\w-]+')
_SUBREDDIT = re.compile(r'(?<![\w/])/?r/\w+')
_TAG = re.compile(r'</?(?:a|b|br|code|div|em|i|img|li|ol|p|pre|span|strong|'
                  r'table|td|tr|ul)(?:\s+[a-z][^<>]*)?\s*/?>', re.IGNORECASE)
_CPP = re.compile(r'\bc\+\+', re.IGNORECASE)
_CSHARP = re.compile(r'\bc#', re.IGNORECASE)
_ONE_WORD = re.compile(r'(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])')


def split_one_word(title):
    """Split titles like 'itWorksOnMyMachine', the r/ProgrammerHumor style."""
    return title if ' ' in title.strip() else _ONE_WORD.sub(' ', title)


def join_fields(title, body, ocr=''):
    """Title, body and image text as one string."""
    return '\n'.join(part for part in
                     (split_one_word(title or ''), body or '', ocr or '')
                     if part.strip())


class TextProcessor:
    """Clean, tokenize and shorten words to their dictionary form.

    Grouping and keywords both use ``tokenize``, so the keywords are made of
    the same words that decided the groups.
    """

    def __init__(self):
        self._tokenizer = TweetTokenizer(preserve_case=False, reduce_len=True)
        self._lemmatizer = WordNetLemmatizer()
        self.stop_words = set(stopwords.words('english')) | EXTRA_STOPWORDS
        self._cache = {}

    def clean(self, text):
        """Decode HTML codes, drop HTML tags, mark links and mentions."""
        text = html.unescape(html.unescape(text or '')).replace('\0', ' ')
        text = _TAG.sub(' ', text).replace('\u2019', "'")
        text = text.replace('<', ' ').replace('>', ' ')
        text = _CPP.sub(' cplusplus ', _CSHARP.sub(' csharp ', text))
        text = _URL.sub(f' {URL} ', text)
        text = _MENTION.sub(f' {USER} ', text)
        return _SUBREDDIT.sub(f' {SUBREDDIT} ', text)

    def _shorten(self, word):
        if word not in self._cache:
            verb = self._lemmatizer.lemmatize(word, pos='v')
            self._cache[word] = self._lemmatizer.lemmatize(verb, pos='n')
        return self._cache[word]

    def tokenize(self, text):
        """Return the words that can say something about a post's topic."""
        words = []
        for token in self._tokenizer.tokenize(self.clean(text)):
            if token in PLACEHOLDERS or token in SHORT_WORDS:
                words.append(token)
            elif (len(token) > 2 and token.isascii() and token.isalpha()
                  and token not in self.stop_words):
                word = self._shorten(token)
                if len(word) > 2 and word not in self.stop_words:
                    words.append(word)
        return words
