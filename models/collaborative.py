import numpy as np
from scipy.sparse import csr_matrix
from sklearn.metrics.pairwise import cosine_similarity
from utils.data_loader import load_ratings, load_movies


# we'll cache these so we only compute once
_similarity_matrix = None
_movie_index = None
_index_to_movie = None


def _build_similarity():
    """Build the item-item similarity matrix from user ratings.
    Each movie becomes a vector of user ratings, and we compare movies
    using cosine similarity on those vectors."""
    global _similarity_matrix, _movie_index, _index_to_movie

    ratings_df = load_ratings()

    # only keep movies with enough ratings — otherwise similarity is unreliable
    movie_counts = ratings_df['movieId'].value_counts()
    popular_movies = movie_counts[movie_counts >= 10].index  # type: ignore[attr]
    ratings_df = ratings_df[ratings_df['movieId'].isin(popular_movies)]

    # map movieIds to matrix indices (0, 1, 2, ...)
    unique_movies = ratings_df['movieId'].unique()
    unique_users = ratings_df['userId'].unique()

    movie_to_idx = {mid: i for i, mid in enumerate(unique_movies)}
    user_to_idx = {uid: i for i, uid in enumerate(unique_users)}

    # build a sparse matrix: rows = movies, cols = users
    row_indices = ratings_df['movieId'].map(movie_to_idx).values
    col_indices = ratings_df['userId'].map(user_to_idx).values
    values = ratings_df['rating'].values

    matrix = csr_matrix(
        (values, (row_indices, col_indices)),
        shape=(len(unique_movies), len(unique_users))
    )

    # cosine similarity between all pairs of movies
    _similarity_matrix = cosine_similarity(matrix)
    _movie_index = movie_to_idx
    _index_to_movie = {i: mid for mid, i in movie_to_idx.items()}


def recommend_collaborative(movie_id, top_n=20):
    """Given a movie, find the top_n most similar movies based on
    how users rated them (item-item collaborative filtering)."""

    # build the matrix on first call
    if _similarity_matrix is None or _movie_index is None or _index_to_movie is None:
        _build_similarity()
    assert _similarity_matrix is not None
    assert _movie_index is not None
    assert _index_to_movie is not None

    movies_df = load_movies()

    # if this movie doesn't have enough ratings, we can't recommend
    if movie_id not in _movie_index:
        return []

    idx = _movie_index[movie_id]
    sim_scores = _similarity_matrix[idx]

    # get indices of most similar movies (skip the movie itself)
    similar_indices = np.argsort(sim_scores)[::-1]

    results = []
    for i in similar_indices:
        candidate_id = _index_to_movie[i]
        if candidate_id == movie_id:
            continue

        movie_info = movies_df[movies_df['movieId'] == candidate_id]
        if movie_info.empty:
            continue

        row = movie_info.iloc[0]
        results.append({
            'movieId': int(candidate_id),
            'title': row['title'],
            'genres': row['genres'],
            'score': float(sim_scores[i]),
        })

        if len(results) >= top_n:
            break

    return results
