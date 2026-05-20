import pandas as pd
import os

# figure out where the dataset folder lives relative to this file
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASET_DIR = os.path.join(BASE_DIR, 'dataset')


def load_movies():
    """Read movies.csv and return a dataframe with movieId, title, genres."""
    path = os.path.join(DATASET_DIR, 'movies.csv')
    df = pd.read_csv(path)
    return df


def load_ratings():
    """Read ratings.csv — each row is one user rating for a movie."""
    path = os.path.join(DATASET_DIR, 'ratings.csv')
    df = pd.read_csv(path)
    return df


def load_tags():
    """Read tags.csv — free-text tags that users applied to movies."""
    path = os.path.join(DATASET_DIR, 'tags.csv')
    df = pd.read_csv(path)
    return df


def load_links():
    """Read links.csv — has IMDB and TMDB ids for each movie."""
    path = os.path.join(DATASET_DIR, 'links.csv')
    df = pd.read_csv(path)
    return df


def load_all():
    """Load every dataset file and return them as a dict for convenience."""
    return {
        'movies': load_movies(),
        'ratings': load_ratings(),
        'tags': load_tags(),
        'links': load_links(),
    }
