import re
from collections import Counter
from flask import Flask, render_template, request, jsonify
from utils.data_loader import load_movies
from models.collaborative import recommend_collaborative
from models.genre_based import recommend_genre
from models.tag_based import recommend_tag
from models.content_based import recommend_content
from models.hybrid import recommend_hybrid

app = Flask(__name__)

# load movie data once at startup so searches are fast
movies_df = load_movies()

# pull out all unique genres from the dataset for the filter dropdown
_all_genres = sorted(set(
    g for genres_str in movies_df['genres'].dropna()
    for g in genres_str.split('|')
    if g != '(no genres listed)'
))


def parse_year(title):
    """Pull the year out of a title like 'Toy Story (1995)'."""
    match = re.search(r'\((\d{4})\)', title)
    return int(match.group(1)) if match else None


def get_shared_genres(source_genres, rec_genres):
    """Figure out which genres two movies have in common."""
    src = set(source_genres.split('|'))
    rec = set(rec_genres.split('|'))
    shared = src & rec - {'(no genres listed)'}
    return sorted(shared)


def build_explanation(method, source_title, source_genres, rec_genres):
    """Create a human-readable reason why a movie was recommended.
    Each method gets its own style of explanation."""
    if method == 'collaborative':
        return f'Users who rated "{source_title}" similarly also rated this movie highly'
    elif method == 'genre':
        shared = get_shared_genres(source_genres, rec_genres)
        if shared:
            return f'Shares genres: {", ".join(shared)}'
        return 'Similar genre profile'
    elif method == 'tag':
        return 'Similar user-assigned tags'
    elif method == 'content':
        shared = get_shared_genres(source_genres, rec_genres)
        if shared:
            return f'Similar content profile — shared genres: {", ".join(shared)}'
        return 'Similar content profile (genres + tags)'
    elif method == 'hybrid':
        return 'Recommended by multiple methods (collaborative + genre + content)'
    return ''


def compute_stats(recommendations):
    """Calculate summary statistics from all recommendation results."""
    all_scores = []
    genre_counter = Counter()
    method_counts = {}

    for method, recs in recommendations.items():
        method_counts[method] = len(recs)
        for movie in recs:
            all_scores.append(movie['score'])
            for g in movie['genres'].split('|'):
                if g != '(no genres listed)':
                    genre_counter[g] += 1

    if not all_scores:
        return {
            'total': 0,
            'avg_score': 0,
            'max_score': 0,
            'min_score': 0,
            'most_common_genre': 'N/A',
            'method_counts': method_counts,
        }

    return {
        'total': len(all_scores),
        'avg_score': round(sum(all_scores) / len(all_scores), 4),
        'max_score': round(max(all_scores), 4),
        'min_score': round(min(all_scores), 4),
        'most_common_genre': genre_counter.most_common(1)[0][0] if genre_counter else 'N/A',
        'method_counts': method_counts,
    }


def build_comparison_table(recommendations):
    """Build a table showing how each movie scores across different methods.
    Only movies that appear in at least one method get a row."""
    movie_scores = {}  # title -> {method: score}

    for method, recs in recommendations.items():
        for movie in recs:
            title = movie['title']
            if title not in movie_scores:
                movie_scores[title] = {
                    'title': title,
                    'genres': movie['genres'],
                    'year': parse_year(title),
                    'scores': {},
                }
            movie_scores[title]['scores'][method] = movie['score']

    # sort by how many methods recommended the movie (most first)
    rows = sorted(movie_scores.values(),
                  key=lambda x: len(x['scores']), reverse=True)
    return rows


def enrich_recommendations(recommendations, source_title, source_genres):
    """Add year, explanation, and method label to each recommendation."""
    enriched = {}
    for method, recs in recommendations.items():
        enriched_recs = []
        for movie in recs:
            enriched_recs.append({
                **movie,
                'year': parse_year(movie['title']),
                'method': method,
                'explanation': build_explanation(
                    method, source_title, source_genres, movie['genres']
                ),
                'genre_list': [
                    g for g in movie['genres'].split('|')
                    if g != '(no genres listed)'
                ],
            })
        enriched[method] = enriched_recs
    return enriched


@app.route('/')
def home():
    """Show the main search page."""
    return render_template('index.html')


@app.route('/autocomplete')
def autocomplete():
    """Return matching movie titles for the search bar.
    We do a case-insensitive substring match on the query."""
    query = request.args.get('q', '').strip().lower()
    if not query or len(query) < 2:
        return jsonify([])

    # find movies whose title contains the search text
    matches = movies_df[movies_df['title'].str.lower().str.contains(query, na=False)]
    # send back the first 10 results to keep it snappy
    results = []
    for _, row in matches.head(10).iterrows():
        results.append({
            'movieId': int(row['movieId']),
            'title': row['title'],
            'genres': row['genres'],
            'year': parse_year(row['title']),
        })
    return jsonify(results)


@app.route('/api/genres')
def api_genres():
    """Return all unique genres from the dataset for filter dropdowns."""
    return jsonify(_all_genres)


@app.route('/recommend', methods=['GET'])
def recommend():
    """Show recommendations for a selected movie.
    Runs all 5 methods, computes stats, builds comparison data."""
    movie_id = request.args.get('movie_id', type=int)
    if movie_id is None:
        return render_template('index.html', error="Please select a movie first.")

    movie = movies_df[movies_df['movieId'] == movie_id]
    if movie.empty:
        return render_template('index.html', error="Movie not found.")

    selected = movie.iloc[0]
    source_title = selected['title']
    source_genres = selected['genres']

    # run each recommendation method
    raw_recommendations = {
        'collaborative': recommend_collaborative(movie_id),
        'genre': recommend_genre(movie_id),
        'tag': recommend_tag(movie_id),
        'content': recommend_content(movie_id),
        'hybrid': recommend_hybrid(movie_id),
    }

    # enrich results with year, explanations, genre lists
    recommendations = enrich_recommendations(
        raw_recommendations, source_title, source_genres
    )

    # compute statistics from all results
    stats = compute_stats(raw_recommendations)

    # build comparison table
    comparison = build_comparison_table(raw_recommendations)

    # prepare selected movie info with parsed year and genre list
    selected_info = {
        'movieId': int(selected['movieId']),
        'title': source_title,
        'genres': source_genres,
        'year': parse_year(source_title),
        'genre_list': [
            g for g in source_genres.split('|')
            if g != '(no genres listed)'
        ],
    }

    return render_template(
        'results.html',
        selected_movie=selected_info,
        recommendations=recommendations,
        stats=stats,
        comparison=comparison,
        all_genres=_all_genres,
    )


if __name__ == '__main__':
    app.run(debug=True, port=5000)
