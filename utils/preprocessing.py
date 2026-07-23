import re
import pandas as pd
from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
from sklearn.feature_extraction.text import TfidfVectorizer

_stopword_factory = StopWordRemoverFactory()
_stopword_remover = _stopword_factory.create_stop_word_remover()

_stemmer_factory = StemmerFactory()
_stemmer = _stemmer_factory.create_stemmer()

def case_folding(text):
    return str(text).lower()

def remove_url(text):
    return re.sub(r'https?://\S+|www\.\S+', '', text)

def remove_mention(text):
    return re.sub(r'@\w+', '', text)

def remove_hashtag(text):
    return re.sub(r'#\w+', '', text)

def remove_number(text):
    return re.sub(r'\d+', '', text)

def remove_punctuation(text):
    return re.sub(r'[^\w\s]', ' ', text)

def whitespace_normalization(text):
    return ' '.join(text.split())

def clean_text_pipeline(text):
    step1 = case_folding(text)
    step2 = remove_url(step1)
    step3 = remove_mention(step2)
    step4 = remove_hashtag(step3)
    step5 = remove_number(step4)
    step6 = remove_punctuation(step5)
    step7 = whitespace_normalization(step6)
    return step7

def tokenize_text(text):
    cleaned = clean_text_pipeline(text)
    return cleaned.split()

def remove_stopwords(text):
    cleaned = clean_text_pipeline(text)
    return _stopword_remover.remove(cleaned)

def stem_text(text):
    no_stop = remove_stopwords(text)
    return _stemmer.stem(no_stop)

def get_single_text_steps(text):
    cf = case_folding(text)
    url_rem = remove_url(cf)
    men_rem = remove_mention(url_rem)
    hash_rem = remove_hashtag(men_rem)
    num_rem = remove_number(hash_rem)
    punc_rem = remove_punctuation(num_rem)
    clean = whitespace_normalization(punc_rem)
    tokens = clean.split()
    no_stop = _stopword_remover.remove(clean)
    stemmed = _stemmer.stem(no_stop)
    
    return {
        "review_asli": text,
        "case_folding": cf,
        "cleaning": clean,
        "token": tokens,
        "token_str": ", ".join(tokens),
        "stopword_removal": no_stop,
        "stemming": stemmed
    }

def preprocess_dataframe(df):
    processed_rows = []
    for idx, row in df.iterrows():
        raw_review = str(row['review'])
        steps = get_single_text_steps(raw_review)
        processed_rows.append(steps)
    
    proc_df = pd.DataFrame(processed_rows)
    if 'sentiment' in df.columns:
        proc_df['sentiment'] = df['sentiment']
        
    vectorizer = TfidfVectorizer(max_features=50)
    tfidf_matrix = vectorizer.fit_transform(proc_df['stemming'])
    feature_names = vectorizer.get_feature_names_out()
    
    tfidf_summaries = []
    for i in range(len(proc_df)):
        row_vec = tfidf_matrix[i].toarray()[0]
        top_indices = row_vec.argsort()[-3:][::-1]
        terms = [f"{feature_names[j]}:{row_vec[j]:.2f}" for j in top_indices if row_vec[j] > 0]
        tfidf_summaries.append(", ".join(terms) if terms else "N/A")
        
    proc_df['tfidf'] = tfidf_summaries
    return proc_df
