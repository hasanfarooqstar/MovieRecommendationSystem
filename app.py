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
    results = matches.head(10)[['movieId', 'title']].to_dict(orient='records')
    return jsonify(results)


@app.route('/recommend', methods=['GET'])
def recommend():
    """Show recommendations for a selected movie.
    For now just display the selected movie — methods will be added next."""
    movie_id = request.args.get('movie_id', type=int)
    if movie_id is None:
        return render_template('index.html', error="Please select a movie first.")

    movie = movies_df[movies_df['movieId'] == movie_id]
    if movie.empty:
        return render_template('index.html', error="Movie not found.")

    selected = movie.iloc[0]

    # run each recommendation method
    recommendations = {
        'collaborative': recommend_collaborative(movie_id),
        'genre': recommend_genre(movie_id),
        'tag': recommend_tag(movie_id),
        'content': recommend_content(movie_id),
        'hybrid': recommend_hybrid(movie_id),
    }

    return render_template(
        'results.html',
        selected_movie=selected,
        recommendations=recommendations,
    )


if __name__ == '__main__':
    app.run(debug=True, port=5000)
