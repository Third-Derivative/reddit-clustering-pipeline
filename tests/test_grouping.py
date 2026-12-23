"""Training, keywords, choosing the number of groups, and new posts."""
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

import cluster_posts
from grouping import (PostGrouper, compare_group_counts, most_stable,
                      telling_words, training_posts)
from store import PostStore
from textproc import URL

SAMPLE = Path(__file__).parent.parent / 'data' / 'sample_posts.csv'
DOCS_WITH_LINKS = [[URL, 'job', 'pay']] * 4 + [['model', 'loss']] * 6


@pytest.fixture(scope='module')
def trained(tmp_path_factory):
    folder = tmp_path_factory.mktemp('run')
    base = ['--db', str(folder / 'p.db'), '--models', str(folder / 'models'),
            '--results', str(folder / 'results')]
    assert cluster_posts.main(base + [
        '--import-csv', str(SAMPLE), '--train', '--min-df', '2']) == 0
    return folder, base


def test_words_common_to_all_groups_are_not_keywords():
    docs = [['like', 'job', 'interview']] * 5 + [['like', 'model', 'loss']] * 5
    words = telling_words(docs, [0] * 5 + [1] * 5, top=2)
    assert set(words[0]) == {'job', 'interview'}
    assert set(words[1]) == {'model', 'loss'}


def test_keywords_use_the_same_words_as_the_groups(trained):
    folder, _ = trained
    grouper = PostGrouper.load(folder / 'models')
    shown = {w for words in grouper.keywords.values() for w in words}
    assert shown and not shown & grouper.text.stop_words


def test_group_count_finds_three_clear_groups():
    rng = np.random.default_rng(1)
    centers = np.eye(3).repeat(40, axis=0)
    points = centers + rng.normal(0, 0.05, centers.shape)
    rows = compare_group_counts(points, choices=range(2, 7))
    assert most_stable(rows) == 3
    assert rows[1]['stability'] == 1


def test_classify_prints_a_group_and_admits_unknown_words(trained, capsys):
    _, base = trained
    assert cluster_posts.main(base + ['--classify', 'python course']) == 0
    assert capsys.readouterr().out.startswith('Group ')
    assert cluster_posts.main(base + ['--classify', 'qwzx blorp']) == 0
    assert capsys.readouterr().out.startswith('No group')


def test_a_link_alone_is_not_a_topic(trained):
    folder, _ = trained
    grouper = PostGrouper.load(folder / 'models')
    grouper.fit_groups(grouper.fit_vectors(DOCS_WITH_LINKS), DOCS_WITH_LINKS,
                       2)
    assert URL in grouper.tfidf.vocabulary_
    assert grouper.assign([[URL], [URL, 'qwzx']]) == [None, None]
    assert grouper.assign([[URL, 'job']])[0] is not None


def test_classify_splits_titles_written_as_one_word(trained, capsys):
    _, base = trained
    answers = []
    for title in ('pythonCourseInterview', 'python course interview'):
        assert cluster_posts.main(base + ['--classify', title]) == 0
        answers.append(capsys.readouterr().out)
    assert answers[0] == answers[1] and answers[0].startswith('Group ')


def test_live_loop_places_new_posts(trained):
    folder, _ = trained
    store = PostStore(folder / 'p.db')
    store.add([{'id': 'new1', 'title': 'Python project for a second interview',
                'subreddit': 'csMajors'}])
    cluster_posts.watch(store, folder / 'models', minutes=0, rounds=1)
    new = {p['id']: p['cluster_id'] for p in store.posts()}['new1']
    grouper = PostGrouper.load(folder / 'models')
    assert new == grouper.assign([grouper.text.tokenize(
        'Python project for a second interview')])[0]


def test_same_result_on_a_second_run(trained, tmp_path):
    folder, _ = trained
    cluster_posts.main(['--db', str(tmp_path / 'p.db'),
                        '--models', str(tmp_path / 'm'),
                        '--results', str(tmp_path / 'r'),
                        '--import-csv', str(SAMPLE), '--train',
                        '--min-df', '2'])
    again = PostGrouper.load(tmp_path / 'm')
    assert again.keywords == PostGrouper.load(folder / 'models').keywords
    first = {p['id']: p['cluster_id'] for p in
             PostStore(folder / 'p.db').posts()}
    second = [p for p in PostStore(tmp_path / 'p.db').posts()
              if p['cluster_id'] is not None]
    assert len(second) > 40
    assert all(first[p['id']] == p['cluster_id'] for p in second)


def test_missing_model_gives_a_message(tmp_path, capsys):
    code = cluster_posts.main(['--db', str(tmp_path / 'p.db'), '--models',
                               str(tmp_path / 'none'), '--classify', 'hi'])
    assert code == 1
    assert 'Run --train first' in capsys.readouterr().err


def test_reposts_and_weekly_threads_count_once():
    long = 'Ask your questions about getting started here. ' * 4
    posts = [{'title': t, 'body': b, 'ocr_text': ''} for t, b in (
        ('Weekly thread 1', long), ('Weekly thread 2', long),
        ('Help', ''), ('help ', ''), ('Other', 'title'), ('More', 'title'))]
    assert Counter(p['title'] for p in training_posts(posts)) == Counter(
        ['Weekly thread 1', 'Help', 'Other', 'More'])
