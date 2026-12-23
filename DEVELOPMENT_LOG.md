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

## 2026-12-23: speed checked, nothing changed

- With 5,000 real posts, importing takes 2 seconds, training 14 and sorting one
  new post 1 (four-core machine). Training is done rarely, so it was left alone.

## 2026-12-23: every number checked a second way

- Group sizes, keywords, stability, silhouette and the match with subreddits
  were worked out again with separate code. All agree.
- The first version's range (0.185 to 0.288) came from five seeds. Over 30 seeds
  it is 0.11 to 0.30. The README also has a yardstick now: "has a body or not"
  scores 0.34, above the groups' 0.29.
- `--classify` splits titles written as one word, as training does. A text with
  only a link or a mention in it gets no group.
- A dump that ends on an empty field lost its last row. It no longer does. The
  real export doesn't end that way.
- `a <b && c> d` was still deleted as an HTML tag.
- With `--ocr` and no Tesseract, the scraper now stops and says so. It used to
  skip every image.
- Another number of processor threads moves a few posts between groups. The
  README says so.

## What went wrong, and next time

In the class version:

- New posts could land next to groups that belonged to an older model.
- The number of groups was picked by hand, and k-means ran from one start.
- Sorting a new post broke with a newer scikit-learn, and no test noticed.

In the final version, until December 23:

- The match with subreddits was shown without a simple yardstick next to it, so
  0.29 looked better than it is.

Next time:

- Save the model and its groups together, or not at all.
- Test the whole path on a tiny file: import, train, sort one post.
- Ask whether the groups stay the same when a fifth of the posts is left out.
- Keep logins in the environment and people's names out of the data from the
  first commit.
