from models.collaborative import recommend_collaborative
from models.genre_based import recommend_genre
from models.content_based import recommend_content


# how much each method contributes to the final score
WEIGHTS = {
    'collaborative': 0.4,
    'genre': 0.2,
    'content': 0.4,
}


def recommend_hybrid(movie_id, top_n=20):
    """Combine results from multiple methods into one ranked list.
    Each method returns scored movies — we merge them and compute
    a weighted average score to get the best of all approaches."""

    # grab results from each method (more than top_n so we have overlap to merge)
    collab_results = recommend_collaborative(movie_id, top_n=15)
    genre_results = recommend_genre(movie_id, top_n=15)
    content_results = recommend_content(movie_id, top_n=15)

    # collect scores per movie title from each method
    score_map = {}  # title -> {'scores': {method: score}, 'genres': str, 'movieId': int}

    for method_name, results in [('collaborative', collab_results),
                                  ('genre', genre_results),
                                  ('content', content_results)]:
        for movie in results:
            title = movie['title']
            if title not in score_map:
                score_map[title] = {'scores': {}, 'genres': movie['genres'], 'movieId': movie.get('movieId', 0)}
            score_map[title]['scores'][method_name] = movie['score']

    # compute weighted average for each movie
    ranked = []
    for title, info in score_map.items():
        total_score = 0.0
        total_weight = 0.0

        for method, weight in WEIGHTS.items():
            if method in info['scores']:
                total_score += weight * info['scores'][method]
                total_weight += weight

        # normalize by the weights we actually used
        # (not every movie appears in every method's results)
        avg_score = total_score / total_weight if total_weight > 0 else 0

        ranked.append({
            'movieId': info['movieId'],
            'title': title,
            'genres': info['genres'],
            'score': round(avg_score, 4),
        })

    # sort by combined score, pick the top ones
    ranked.sort(key=lambda x: x['score'], reverse=True)
    return ranked[:top_n]
