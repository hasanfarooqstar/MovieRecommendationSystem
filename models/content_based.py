import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from utils.data_loader import load_movies, load_tags


# cache
_tfidf_matrix = None
_movie_ids = None


def _build_content_profiles():
    """Build a content profile for every movie by combining its genres
    and any user tags into one text blob. This way even movies without
    tags still have genre words to match on."""
    global _tfidf_matrix, _movie_ids

    movies_df = load_movies()
    tags_df = load_tags()

    tags_df = tags_df.dropna(subset=['tag'])
    tags_df['tag'] = tags_df['tag'].str.lower()

    # collect all tags per movie into one string
    tag_groups = tags_df.groupby('movieId')['tag'].apply(lambda x: ' '.join(x))

    # build a content string for each movie: genres (with pipes replaced by spaces) + tags
    content_parts = []
    ids = []

    for _, row in movies_df.iterrows():
        mid = row['movieId']
        # turn "Action|Adventure|Comedy" into "action adventure comedy"
        genre_text = row['genres'].replace('|', ' ').lower()

        # add tags if this movie has any
        tag_text = tag_groups.get(mid, '')

        # combine them — genres repeated to give them more weight
        # since every movie has genres but not every movie has tags
        combined = f"{genre_text} {genre_text} {tag_text}"
        content_parts.append(combined)
        ids.append(mid)

    vectorizer = TfidfVectorizer(stop_words='english', max_features=5000)
    _tfidf_matrix = vectorizer.fit_transform(content_parts)
    _movie_ids = np.array(ids)


def recommend_content(movie_id, top_n=20):
    """Find similar movies using combined genre + tag content profiles."""

    if _tfidf_matrix is None or _movie_ids is None:
        _build_content_profiles()
    assert _tfidf_matrix is not None
    assert _movie_ids is not None

    movies_df = load_movies()

    idx_array = np.where(_movie_ids == movie_id)[0]
    if len(idx_array) == 0:
        return []

    idx = idx_array[0]

    # compare this movie's content profile against all others
    similarities = cosine_similarity(_tfidf_matrix[idx], _tfidf_matrix)[0]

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
