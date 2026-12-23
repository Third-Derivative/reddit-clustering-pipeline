"""Reading the dump and keeping posts in SQLite."""
import pytest

from store import PostStore, parse_dump


@pytest.fixture
def store(tmp_path):
    return PostStore(tmp_path / 'posts.db')


def test_dump_with_nulls_quotes_and_line_breaks():
    raw = ('"a1","He said \\"hi\\", twice",\\N,"C:\\\\temp\\\nnext, line"\n'
           '"a2","N","",\\N\n')
    assert parse_dump(raw) == [
        ['a1', 'He said "hi", twice', None, 'C:\\temp\nnext, line'],
        ['a2', 'N', '', None]]


def test_last_row_survives_an_empty_field_at_the_end():
    assert parse_dump('"a","b"\n"c",') == [['a', 'b'], ['c', '']]
    assert parse_dump('"a",\n') == [['a', '']]


def test_import_keeps_title_body_and_subreddit(store, tmp_path):
    dump = tmp_path / 'dump.csv'
    dump.write_text('"a1","A title",\\N,\\N,\\N,\\N,"1757000000",\\N,'
                    '"python","First\\\n\\\nsecond"\n', encoding='utf-8')
    assert store.import_csv(dump) == 1
    assert store.import_csv(dump) == 0
    post, = store.posts()
    assert (post['title'], post['body'], post['subreddit']) == (
        'A title', 'First\n\nsecond', 'python')
    assert not {'author', 'url'} & set(post)


def test_import_refuses_an_ordinary_csv(store, tmp_path):
    other = tmp_path / 'other.csv'
    other.write_text('id,title\n1,hello\n', encoding='utf-8')
    with pytest.raises(ValueError, match='ten fields'):
        store.import_csv(other)


def test_new_posts_are_those_without_a_group(store):
    store.add([{'id': 'a'}, {'id': 'b'}])
    store.set_groups(['a'], [0])
    assert [p['id'] for p in store.posts(only_new=True)] == ['b']
    store.clear_groups()
    assert len(store.posts(only_new=True)) == 2
