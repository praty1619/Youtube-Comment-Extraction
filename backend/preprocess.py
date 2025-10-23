import re, html, emoji, spacy
nlp = spacy.load("en_core_web_sm", disable=["parser", "ner"])

URL_RE = re.compile(r'https?://\S+|www\.\S+')
MENTION_RE = re.compile(r'@\w+')
NON_PRINT_RE = re.compile(r'[\r\n\t]+')

def strip_html(text):
    return re.sub(r'<.*?>', '', text)

def remove_emojis(text):
    return emoji.replace_emoji(text, replace='')

def normalize_whitespace(text):
    return re.sub(r'\s+', ' ', text).strip()

def clean_text(text):
    if not text: return ""
    text = html.unescape(text)
    text = strip_html(text)
    text = URL_RE.sub('', text)
    text = MENTION_RE.sub('', text)
    text = NON_PRINT_RE.sub(' ', text)
    text = remove_emojis(text)
    text = normalize_whitespace(text)
    return text

def preprocess(text, lemmatize=True, remove_stopwords=True):
    text = clean_text(text).lower()
    doc = nlp(text)
    tokens = []
    for t in doc:
        if t.is_space or t.is_punct: continue
        if remove_stopwords and t.is_stop: continue
        tokens.append(t.lemma_ if lemmatize else t.text)
    return " ".join(tokens)
