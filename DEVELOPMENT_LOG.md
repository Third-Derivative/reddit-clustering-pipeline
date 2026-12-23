# Development log

## 2026-12-22

- Removed a Reddit app login and a database password from the scraper; it now
  reads its login from the environment and stops when something is missing.
- Replaced MySQL with one SQLite file. Author names and links aren't stored.
- Fixed `--classify` and the live loop: with scikit-learn 1.10 both failed,
  because the groups were learned on 32-bit numbers and asked about 64-bit
  ones.
- Posts added with `--update-emb` got no group until everything was regrouped.
  `--update` replaces it and gives them one.
- Training now redoes the groups too. Before, it could leave old groups next
  to new vectors.
- "cpu/gpu" and "your/mine" were read as mentions of users and subreddits.
  Link, user and subreddit markers were mixed up with the ordinary words.
- Code such as `a < b ... c > d` was deleted as if it were an HTML tag.
- Reposts and weekly threads with the same text count once.
- Post vectors are scaled to the same length, use 100 numbers instead of 256,
  and k-means tries ten starts instead of one.
- The scraper gave up to 1,000 posts to each subreddit in turn until its total
  ran out, so the last ones could get none. Each now gets an equal share.
- Keywords, and the number of groups, are chosen as the README describes.
- Removed the duplicate scraper in `legacy/`, and the scatter plot, which
  showed the first version's four groups.
- Renamed `clust_improved.py` to `cluster_posts.py` and `reddit_scraper_v2.py`
  to `scrape_posts.py`.
- Added tests and a made-up sample file.
