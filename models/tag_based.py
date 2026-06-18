import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from utils.data_loader import load_tags, load_movies


# cache
_tfidf_matrix = None
_movie_ids = None


def _build_tag_profiles():
    """Combine all user tags for each movie into a single string,
    then convert those strings into TF-IDF vectors so we can
    compare movies by their tag content."""
    global _tfidf_matrix, _movie_ids

    tags_df = load_tags()

    # some tags might be NaN — drop those
    tags_df = tags_df.dropna(subset=['tag'])

    # lowercase everything so "Funny" and "funny" count as the same tag
    tags_df['tag'] = tags_df['tag'].str.lower()

    # group all tags per movie into one big string
    tag_groups = tags_df.groupby('movieId')['tag'].apply(lambda x: ' '.join(x))

    # only movies that have at least one tag
    tagged_movie_ids = tag_groups.index.values
    tag_texts = tag_groups.values

    # TF-IDF turns each movie's tag text into a weighted vector
    vectorizer = TfidfVectorizer(stop_words='english', max_features=5000)
    _tfidf_matrix = vectorizer.fit_transform(tag_texts)
    _movie_ids = tagged_movie_ids


def recommend_tag(movie_id, top_n=20):
    """Find movies with similar user-assigned tags."""

    if _tfidf_matrix is None or _movie_ids is None:
        _build_tag_profiles()
    assert _tfidf_matrix is not None
    assert _movie_ids is not None

    movies_df = load_movies()

    # check if this movie has any tags at all
    idx_array = np.where(_movie_ids == movie_id)[0]
    if len(idx_array) == 0:
        return []

    idx = idx_array[0]

    # compare this movie's tag vector against all others
    similarities = cosine_similarity(_tfidf_matrix[idx], _tfidf_matrix)[0]

    # highest similarity first
    similar_indices = np.argsort(similarities)[::-1]

    results = []
    for i in similar_indices:
        if _movie_ids[i] == movie_id:
            continue
        if similarities[i] == 0:
            break

        movie_info = movies_df[movies_df['movieId'] == _movie_ids[i]]
        if movie_info.empty:
            continue

        row = movie_info.iloc[0]
        results.append({
            'movieId': int(_movie_ids[i]),
            'title': row['title'],
            'genres': row['genres'],
            'score': float(similarities[i]),
        })

        if len(results) >= top_n:
            break

    return results
