"""The scraper, with a stand-in for Reddit."""
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

import scrape_posts
from store import PostStore

ROOT = Path(__file__).parent.parent


class FakeReddit:
    """Gives each subreddit five numbered posts."""

    def subreddit(self, name):
        posts = [SimpleNamespace(
            id=f'{name}{i}', title=f'Post {i}', selftext='Text',
            created_utc=1757000000.0 + i, url='https://i.example/p.png?x=1',
            author=SimpleNamespace(name='somebody')) for i in range(5)]
        return SimpleNamespace(new=lambda limit: posts[:limit])


def test_stops_and_names_what_is_missing():
    with pytest.raises(SystemExit, match='REDDIT_CLIENT_SECRET'):
        scrape_posts.read_login({'REDDIT_CLIENT_ID': 'x',
                                 'REDDIT_USER_AGENT': 'y'})


def test_env_file_does_not_override_real_variables(tmp_path, monkeypatch):
    path = tmp_path / '.env'
    path.write_text('# note\nREDDIT_CLIENT_ID="file"\nREDDIT_USER_AGENT=me\n')
    monkeypatch.setenv('REDDIT_CLIENT_ID', 'real')
    monkeypatch.setenv('REDDIT_USER_AGENT', '')
    monkeypatch.delenv('REDDIT_USER_AGENT')
    scrape_posts.read_env_file(path)
    assert scrape_posts.os.environ['REDDIT_CLIENT_ID'] == 'real'
    assert scrape_posts.os.environ['REDDIT_USER_AGENT'] == 'me'


def test_every_subreddit_gets_a_share(tmp_path):
    assert scrape_posts.share_evenly(5000, 20) == [250] * 20
    assert sum(scrape_posts.share_evenly(7, 3)) == 7
    store = PostStore(tmp_path / 'p.db')
    assert scrape_posts.scrape(FakeReddit(), store, ['a', 'b', 'c'], 6) == 6
    assert {p['subreddit'] for p in store.posts()} == {'a', 'b', 'c'}
    assert scrape_posts.scrape(FakeReddit(), store, ['a', 'b', 'c'], 6) == 0


def test_no_author_is_kept_and_image_text_is_optional(tmp_path):
    post = next(iter(FakeReddit().subreddit('a').new(1)))
    kept = scrape_posts.to_post(post, 'a')
    assert 'somebody' not in str(kept) and kept['ocr_text'] == ''
    kept = scrape_posts.to_post(post, 'a', read_image=lambda url: 'words')
    assert kept['ocr_text'] == 'words'


def test_missing_tesseract_stops_the_run(monkeypatch):
    class TesseractNotFoundError(OSError):
        pass

    def read(image):
        raise TesseractNotFoundError

    monkeypatch.setitem(sys.modules, 'pytesseract', SimpleNamespace(
        image_to_string=read, TesseractError=RuntimeError,
        TesseractNotFoundError=TesseractNotFoundError))
    monkeypatch.setitem(sys.modules, 'requests', SimpleNamespace(
        RequestException=ValueError, get=lambda url, timeout: SimpleNamespace(
            content=b'', raise_for_status=lambda: None)))
    image = SimpleNamespace(open=lambda data: data,
                            DecompressionBombError=ArithmeticError)
    monkeypatch.setitem(sys.modules, 'PIL', SimpleNamespace(Image=image))
    with pytest.raises(SystemExit, match='Tesseract'):
        scrape_posts.image_text('https://i.example/p.png')


def test_no_login_in_the_code():
    pattern = re.compile(
        r'(client_id|client_secret|password|user_agent)["\']?\s*[=:]'
        r'\s*["\']\w',
        re.IGNORECASE)
    for path in ROOT.glob('*.py'):
        assert not pattern.search(path.read_text(encoding='utf-8')), path.name
