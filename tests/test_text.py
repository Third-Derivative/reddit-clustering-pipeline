"""Cleaning and word lists."""
import pytest

from textproc import SUBREDDIT, URL, USER, TextProcessor, join_fields


@pytest.fixture(scope='module')
def text():
    return TextProcessor()


def test_links_and_mentions_stay_apart_from_ordinary_words(text):
    words = text.tokenize('u/someone posted https://a.example/b in r/python '
                          'about the url field of a user in a subreddit')
    assert [w for w in words if w in (URL, USER, SUBREDDIT)] == [
        USER, URL, SUBREDDIT]
    assert {'url', 'user', 'subreddit'} <= set(words)


def test_slashes_inside_words_are_not_mentions(text):
    words = text.tokenize('cpu/gpu your/mine better/worse')
    assert 'cpu' in words and 'gpu' in words
    assert USER not in words and SUBREDDIT not in words


def test_html_codes_are_decoded(text):
    assert text.tokenize('salt &amp; pepper &#x200B;&nbsp;soup') == [
        'salt', 'pepper', 'soup']


def test_code_between_angle_brackets_survives(text):
    words = text.tokenize('if a < banana and cherry > date use vector<string>')
    assert {'banana', 'cherry', 'string'} <= set(words)
    assert text.tokenize('<b>bold</b><br/>text') == ['bold', 'text']
    assert 'crash' in text.tokenize('if (a <b && crash> 2)')
    assert text.tokenize('<a href="x.y">link</a><br />text') == [
        'link', 'text']


def test_filler_words_and_curly_quotes_are_dropped(text):
    assert text.tokenize('I don\u2019t know, I would really like '
                         'things') == []


def test_language_names_with_symbols(text):
    assert text.tokenize('C++ and C# jobs') == [
        'cplusplus', 'csharp', 'job']


def test_one_word_titles_are_split(text):
    assert text.tokenize(join_fields('deployingLikeAHeroOnFriday', '')) == [
        'deploy', 'hero', 'friday']
