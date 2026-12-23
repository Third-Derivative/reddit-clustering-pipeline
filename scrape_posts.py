"""Fetch new Reddit posts into the local SQLite file.

Needs a Reddit app login in the environment or in a .env file; see
.env.example. Author names and post links are not kept.
"""
import argparse
import os
import sys
from io import BytesIO
from pathlib import Path

from store import DEFAULT_DB, PostStore

SUBREDDITS = [
    'programming', 'technology', 'compsci', 'csMajors', 'learnprogramming',
    'datascience', 'MachineLearning', 'computers', 'hacking', 'coding',
    'cscareerquestions', 'InformationTechnology', 'ArtificialIntelligence',
    'technews', 'buildapc', 'linux', 'opensource', 'python', 'java', 'cpp',
]
LOGIN = ('REDDIT_CLIENT_ID', 'REDDIT_CLIENT_SECRET', 'REDDIT_USER_AGENT')
IMAGE_ENDINGS = ('.jpg', '.jpeg', '.png', '.bmp', '.webp', '.tiff')
MAX_LISTING = 1000  # Reddit's own limit for one listing.


def read_env_file(path='.env'):
    """Add NAME=value lines to the environment; real variables win."""
    if Path(path).exists():
        for line in Path(path).read_text(encoding='utf-8').splitlines():
            name, sign, value = line.strip().partition('=')
            if sign and not name.startswith('#'):
                os.environ.setdefault(name.strip(), value.strip().strip('"\''))


def read_login(env=None):
    """Return the Reddit login, or stop and name what is missing."""
    env = os.environ if env is None else env
    missing = [name for name in LOGIN if not env.get(name)]
    if missing:
        raise SystemExit(f'Missing {", ".join(missing)}. Copy .env.example '
                         'to .env and fill in your own Reddit app login.')
    return {'client_id': env[LOGIN[0]], 'client_secret': env[LOGIN[1]],
            'user_agent': env[LOGIN[2]]}


def share_evenly(total, count):
    """Split ``total`` posts over ``count`` subreddits."""
    base, extra = divmod(total, count)
    return [min(base + (i < extra), MAX_LISTING) for i in range(count)]


def image_text(url):
    """Read the text in an image; empty when it can't be fetched or read."""
    import pytesseract
    import requests
    from PIL import Image
    try:
        reply = requests.get(url, timeout=12)
        reply.raise_for_status()
        return pytesseract.image_to_string(
            Image.open(BytesIO(reply.content))).strip()
    except pytesseract.TesseractNotFoundError:
        raise SystemExit('--ocr needs the program Tesseract. Install it, or '
                         'leave out --ocr.') from None
    except (requests.RequestException, OSError, Image.DecompressionBombError,
            pytesseract.TesseractError) as error:
        print(f'  image skipped: {type(error).__name__}', file=sys.stderr)
        return ''


def to_post(submission, subreddit, read_image=None):
    """Keep the fields that grouping needs."""
    url = getattr(submission, 'url', '') or ''
    is_image = url.lower().split('?')[0].endswith(IMAGE_ENDINGS)
    return {
        'id': submission.id,
        'subreddit': subreddit,
        'title': submission.title or '',
        'body': submission.selftext or '',
        'ocr_text': read_image(url) if read_image and is_image else '',
        'created_utc': int(submission.created_utc or 0) or None,
    }


def scrape(reddit, store, subreddits, total, read_image=None):
    """Fetch the newest posts of each subreddit; return how many were new."""
    added = 0
    for name, limit in zip(subreddits, share_evenly(total, len(subreddits))):
        posts = [to_post(submission, name, read_image)
                 for submission in reddit.subreddit(name).new(limit=limit)]
        new = store.add(posts)
        added += new
        print(f'r/{name}: {len(posts)} fetched, {new} new')
    return added


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--db', type=Path, default=DEFAULT_DB)
    parser.add_argument('--posts', type=int, default=1000,
                        help='how many to fetch over all subreddits')
    parser.add_argument('--subreddits', nargs='+', default=SUBREDDITS)
    parser.add_argument('--ocr', action='store_true',
                        help='also read text in images (needs Tesseract)')
    args = parser.parse_args()
    read_env_file()
    login = read_login()
    import praw
    added = scrape(praw.Reddit(**login), PostStore(args.db), args.subreddits,
                   args.posts, image_text if args.ocr else None)
    print(f'{added} new posts saved in {args.db}')


if __name__ == '__main__':
    main()
