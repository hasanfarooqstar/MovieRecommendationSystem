import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from utils.data_loader import load_movies


# cache so we only compute once
_genre_matrix = None
_movie_ids = None


def _build_genre_matrix():
    """Turn each movie's genre list into a binary vector.
    For example, a movie with 'Action|Comedy' gets 1s in the
    Action and Comedy columns, 0s everywhere else."""
    global _genre_matrix, _movie_ids

    movies_df = load_movies()

    # split pipe-separated genres into columns
    # (no genres listed) gets treated as its own "genre" which is fine
    genres_split = movies_df['genres'].str.get_dummies(sep='|')

    # drop the "(no genres listed)" column if it exists — not useful for matching
    if '(no genres listed)' in genres_split.columns:
        genres_split = genres_split.drop(columns=['(no genres listed)'])

    _genre_matrix = genres_split.values.astype(float)
    _movie_ids = movies_df['movieId'].values


def recommend_genre(movie_id, top_n=20):
    """Find movies with the most similar genre profile using cosine similarity."""

    if _genre_matrix is None or _movie_ids is None:
        _build_genre_matrix()
    assert _genre_matrix is not None
    assert _movie_ids is not None

    movies_df = load_movies()

    # find where our movie is in the array
    idx_array = np.where(_movie_ids == movie_id)[0]
    if len(idx_array) == 0:
        return []

    idx = idx_array[0]
    movie_vector = _genre_matrix[idx].reshape(1, -1)

    # compare this movie's genres to every other movie
    similarities = cosine_similarity(movie_vector, _genre_matrix)[0]

    # sort by similarity, highest first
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
