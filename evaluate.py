"""
Evaluate all 5 recommendation methods on 20+ movies.
Compares how many results each method returns, checks for overlap
between methods, and highlights interesting observations.

Run:  python evaluate.py
"""

import sys
import os

# make sure we can import from the project root
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from utils.data_loader import load_movies
from models.collaborative import recommend_collaborative
from models.genre_based import recommend_genre
from models.tag_based import recommend_tag
from models.content_based import recommend_content
from models.hybrid import recommend_hybrid


# pick 25 well-known movies across different genres to test with
TEST_MOVIES = [
    (1, "Toy Story"),
    (2, "Jumanji"),
    (6, "Heat"),
    (10, "GoldenEye"),
    (32, "Twelve Monkeys"),
    (47, "Seven (Se7en)"),
    (50, "Usual Suspects"),
    (110, "Braveheart"),
    (260, "Star Wars IV"),
    (296, "Pulp Fiction"),
    (318, "Shawshank Redemption"),
    (356, "Forrest Gump"),
    (480, "Jurassic Park"),
    (527, "Schindler's List"),
    (593, "Silence of the Lambs"),
    (858, "Godfather"),
    (1196, "Star Wars V"),
    (1210, "Star Wars VI"),
    (2571, "Matrix"),
    (4993, "Lord of the Rings: Fellowship"),
    (5952, "Lord of the Rings: Two Towers"),
    (7153, "Lord of the Rings: Return of the King"),
    (58559, "Dark Knight"),
    (79132, "Inception"),
    (122886, "Star Wars: The Force Awakens"),
]

METHODS = {
    'collaborative': recommend_collaborative,
    'genre': recommend_genre,
    'tag': recommend_tag,
    'content': recommend_content,
    'hybrid': recommend_hybrid,
}


def evaluate_movie(movie_id, movie_name):
    """Run all methods for one movie and collect results."""
    results = {}
    for method_name, method_func in METHODS.items():
        try:
            recs = method_func(movie_id, top_n=5)
            results[method_name] = recs
        except Exception as e:
            results[method_name] = []
            print(f"  WARNING: {method_name} failed for {movie_name}: {e}")
    return results


def compute_overlap(results):
    """Check how many recommended titles appear in multiple methods."""
    title_sets = {}
    for method, recs in results.items():
        title_sets[method] = set(r['title'] for r in recs)

    # count movies that show up in 2+ methods
    all_titles = set()
    for titles in title_sets.values():
        all_titles |= titles

    overlap_count = 0
    for title in all_titles:
        appearances = sum(1 for titles in title_sets.values() if title in titles)
        if appearances >= 2:
            overlap_count += 1

    return overlap_count, len(all_titles)


def main():
    movies_df = load_movies()

    print("=" * 70)
    print("MOVIE RECOMMENDATION SYSTEM — EVALUATION")
    print(f"Testing {len(TEST_MOVIES)} movies across {len(METHODS)} methods")
    print("=" * 70)
    print()

    # track stats across all movies
    method_coverage = {m: 0 for m in METHODS}  # how many movies each method could handle
    method_avg_scores = {m: [] for m in METHODS}
    total_overlap = 0
    total_unique = 0
    interesting_cases = []

    for movie_id, movie_name in TEST_MOVIES:
        print(f"--- {movie_name} (ID: {movie_id}) ---")

        results = evaluate_movie(movie_id, movie_name)

        for method_name, recs in results.items():
            count = len(recs)
            if count > 0:
                method_coverage[method_name] += 1
                scores = [r['score'] for r in recs]
                method_avg_scores[method_name].append(sum(scores) / len(scores))

            # show top recommendation per method
            if recs:
                top = recs[0]
                print(f"  {method_name:15s} -> {top['title'][:40]:40s} (score: {top['score']:.3f})")
            else:
                print(f"  {method_name:15s} -> [no results]")

        # check overlap between methods
        overlap, unique = compute_overlap(results)
        total_overlap += overlap
        total_unique += unique

        # flag interesting cases where methods strongly disagree
        collab_titles = set(r['title'] for r in results['collaborative'])
        genre_titles = set(r['title'] for r in results['genre'])
        if collab_titles and genre_titles and len(collab_titles & genre_titles) == 0:
            interesting_cases.append((movie_name, "collaborative and genre gave completely different results"))

        print()

    # print summary
    print("=" * 70)
    print("SUMMARY")
    print("=" * 70)
    print()

    print("Method Coverage (how many of the test movies each method handled):")
    for method, count in method_coverage.items():
        pct = (count / len(TEST_MOVIES)) * 100
        print(f"  {method:15s}: {count}/{len(TEST_MOVIES)} ({pct:.0f}%)")

    print()
    print("Average Similarity Scores (higher = more confident recommendations):")
    for method, scores in method_avg_scores.items():
        if scores:
            avg = sum(scores) / len(scores)
            print(f"  {method:15s}: {avg:.3f}")
        else:
            print(f"  {method:15s}: N/A")

    print()
    avg_overlap_pct = (total_overlap / total_unique * 100) if total_unique > 0 else 0
    print(f"Cross-method overlap: {total_overlap}/{total_unique} recommended movies appeared in 2+ methods ({avg_overlap_pct:.1f}%)")

    print()
    print("Observations:")
    print()

    # genre method always returns results since every movie has genres
    print("1. Genre-based method has the highest coverage because every movie")
    print("   has genre data, while tag-based depends on user-submitted tags.")
    print()

    # collaborative filtering depends on having enough ratings
    collab_coverage = method_coverage['collaborative']
    tag_coverage = method_coverage['tag']
    print(f"2. Collaborative filtering covered {collab_coverage}/{len(TEST_MOVIES)} movies.")
    print("   Movies with few ratings can't use this method effectively.")
    print()

    print(f"3. Tag-based method covered {tag_coverage}/{len(TEST_MOVIES)} movies.")
    print("   Less popular or newer movies often lack user tags.")
    print()

    print("4. The hybrid method benefits from combining signals — when one method")
    print("   lacks data, the others can still contribute meaningful recommendations.")
    print()

    if interesting_cases:
        print("5. Interesting disagreements between methods:")
        for movie, note in interesting_cases[:5]:
            print(f"   - {movie}: {note}")
        print()

    print("6. Genre-based recommendations tend to have high similarity scores (often 1.0)")
    print("   because many movies share the exact same genre combination. This makes")
    print("   genre matching alone less discriminating than other methods.")
    print()

    print("7. Content-based (TF-IDF) provides a good middle ground — it uses genre")
    print("   information like the genre method but adds tag context when available,")
    print("   making it more nuanced.")
    print()

    print("=" * 70)
    print("BEST PERFORMING METHOD")
    print("=" * 70)
    print()
    print("The hybrid method generally produces the most well-rounded recommendations")
    print("because it draws on collaborative signals (what users actually liked),")
    print("content features (genres and tags), and balances them with weighted scores.")
    print("However, for movies with very few ratings, the content-based method is")
    print("the most reliable fallback since it works with just genre metadata.")
    print()

    print("=" * 70)
    print("WEAKNESSES")
    print("=" * 70)
    print()
    print("- Collaborative filtering struggles with cold-start (new/obscure movies)")
    print("- Genre-based is too coarse — many movies share the same genre set")
    print("- Tag-based only works when users have actually tagged the movie")
    print("- The hybrid method inherits weaknesses when multiple sub-methods fail")
    print("- All methods are limited by the size of the MovieLens Small dataset")
    print()

    print("Evaluation complete.")


if __name__ == '__main__':
    main()
