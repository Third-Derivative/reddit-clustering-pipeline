"""Group Reddit posts by topic, name the groups, and classify new posts.

Examples:
    python cluster_posts.py --import-csv data/sample_posts.csv
    python cluster_posts.py --train --kmeans auto
    python cluster_posts.py --classify "Which Python course is good?"
"""
import argparse
import csv
import sys
import time
from collections import Counter
from pathlib import Path

from sklearn.metrics import adjusted_mutual_info_score

from grouping import (MIN_WORDS, PostGrouper, compare_group_counts,
                      most_stable, training_posts)
from store import DEFAULT_DB, PostStore


def write_csv(path, rows):
    """Save a list of dicts as CSV."""
    with open(path, 'w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def training_docs(store, grouper):
    """Posts worth learning from, with their words."""
    pairs = [(post, grouper.words(post))
             for post in training_posts(store.posts())]
    pairs = [(post, words) for post, words in pairs
             if len(words) >= MIN_WORDS]
    if len(pairs) < 10:
        raise RuntimeError(f'Only {len(pairs)} usable posts. Import or '
                           'scrape some first.')
    return [post for post, _ in pairs], [words for _, words in pairs]


def train(store, folder, k, min_df, results):
    """Learn the model, choose the number of groups, save groups and keywords.

    Always redone as one step: groups made from an older model don't fit the
    vectors of a newer one.
    """
    grouper = PostGrouper(min_df=min_df)
    posts, docs = training_docs(store, grouper)
    vectors = grouper.fit_vectors(docs)
    results.mkdir(parents=True, exist_ok=True)
    if k == 'auto':
        rows = compare_group_counts(vectors)
        k = most_stable(rows)
        write_csv(results / 'group_counts.csv', rows)
        print(f'{k} groups are the most stable choice of '
              f'{rows[0]["k"]} to {rows[-1]["k"]}')
    labels = grouper.fit_groups(vectors, docs, k)
    grouper.save(folder)
    store.clear_groups()
    store.set_groups([post['id'] for post in posts], labels)

    sizes = Counter(labels.tolist())
    write_csv(results / 'cluster_analysis.csv', [
        {'cluster_id': g, 'posts': sizes[g], 'keywords': ', '.join(words)}
        for g, words in grouper.keywords.items()])
    print(f'Grouped {len(posts)} posts')
    show_groups(grouper, sizes)
    compare_with_subreddits(posts, labels, results)


def compare_with_subreddits(posts, labels, results):
    """Save a table of groups by subreddit and print how well they match.

    The subreddits play no part in the grouping, so this is an outside check.
    Adjusted mutual information is 0 for groups made at random and 1 for a
    perfect match.
    """
    names = [post['subreddit'] for post in posts]
    counts = Counter(zip(names, labels.tolist()))
    write_csv(results / 'group_subreddits.csv', [
        {'subreddit': name, **{f'group_{g}': counts[name, g]
                               for g in range(max(labels) + 1)}}
        for name in sorted(set(names))])
    print(f'Match with subreddits (adjusted mutual information): '
          f'{adjusted_mutual_info_score(names, labels):.3f}')


def show_groups(grouper, sizes):
    """Print the size and keywords of each group."""
    for group, words in grouper.keywords.items():
        print(f'  {group}: {sizes[group]:5d} posts  {", ".join(words[:10])}')


def assign_new(store, grouper):
    """Give every post without a group one; return how many got it."""
    posts = store.posts(only_new=True)
    groups = grouper.assign([grouper.words(post) for post in posts])
    found = [(post['id'], g) for post, g in zip(posts, groups)
             if g is not None]
    store.set_groups([i for i, _ in found], [g for _, g in found])
    return len(found)


def watch(store, folder, minutes, rounds=None):
    """Place new posts every few minutes until stopped with Ctrl+C.

    This only places posts that are already in the file. Run scrape_posts.py
    next to it to bring new ones in.
    """
    while rounds is None or rounds > 0:
        count = assign_new(store, PostGrouper.load(folder))
        print(f'{time.strftime("%H:%M:%S")} placed {count} new posts',
              flush=True)
        if rounds is not None:
            rounds -= 1
            if not rounds:
                break
        time.sleep(minutes * 60)


def group_count(value):
    """Parse --kmeans: a number of 2 or more, or 'auto'."""
    if value == 'auto':
        return value
    if not value.isdigit() or int(value) < 2:
        raise argparse.ArgumentTypeError('use a number from 2 up, or auto')
    return int(value)


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--db', type=Path, default=DEFAULT_DB)
    parser.add_argument('--models', type=Path, default=Path('models'))
    parser.add_argument('--results', type=Path, default=Path('results'))
    parser.add_argument('--import-csv', type=Path, metavar='FILE',
                        help='load a MySQL text dump of posts')
    parser.add_argument('--train', action='store_true',
                        help='learn the model and group all posts')
    parser.add_argument('--kmeans', type=group_count, default='auto',
                        metavar='K', help='number of groups for --train, or '
                        'auto (default) for the most stable number')
    parser.add_argument('--min-df', type=int, default=3,
                        help='ignore words in fewer posts than this')
    parser.add_argument('--update', action='store_true',
                        help='place posts that have no group yet')
    parser.add_argument('--keywords', action='store_true',
                        help='show the groups of the saved model')
    parser.add_argument('--classify', metavar='TEXT',
                        help='say which group a text belongs to')
    parser.add_argument('--realtime', type=float, metavar='MINUTES',
                        help='keep placing new posts at this interval')
    args = parser.parse_args(argv)
    if not (args.import_csv or args.train or args.update or args.keywords
            or args.classify is not None or args.realtime):
        parser.error('nothing to do; see --help')

    store = PostStore(args.db)
    try:
        if args.import_csv:
            print(f'Added {store.import_csv(args.import_csv)} posts')
        if args.train:
            train(store, args.models, args.kmeans, args.min_df, args.results)
        if args.update:
            count = assign_new(store, PostGrouper.load(args.models))
            print(f'Placed {count} new posts')
        if args.keywords:
            grouper = PostGrouper.load(args.models)
            show_groups(grouper, Counter(
                post['cluster_id'] for post in store.posts()))
        if args.classify is not None:
            grouper = PostGrouper.load(args.models)
            group = grouper.assign([grouper.words(
                {'title': args.classify, 'body': ''})])[0]
            if group is None:
                print('No group: none of these words were in the posts.')
            else:
                print(f'Group {group}: '
                      f'{", ".join(grouper.keywords[group][:10])}')
        if args.realtime:
            watch(store, args.models, args.realtime)
    except (RuntimeError, ValueError, OSError) as error:
        print(error, file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print('Stopped')
    return 0


if __name__ == '__main__':
    sys.exit(main())
