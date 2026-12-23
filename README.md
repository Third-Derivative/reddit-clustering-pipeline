# Reddit post groups

**Retired, December 2026.** A class project (DSCI 560, fall 2025), kept as a
finished example. Nobody maintains it.

It fetches Reddit posts, groups them by topic with TF-IDF, SVD and k-means,
names each group with keywords, and can place new posts in a group.

## What changed in the result

The first version printed the same filler words for every group: "like",
"would" and "know" were among the top 15 words of all four. The posts behind
that output are not in the repository, so it can't be rerun. The comparison
below uses 4,541 posts from a related scrape of ten programming and technology
subreddits (January to September 2025).

Both columns describe the same groups:

| Group | Posts | First keyword step | Final keyword step |
| --- | ---: | --- | --- |
| 0 | 358 | like, mcp, code, new, use | ai, agent, tool, slop, openai |
| 1 | 782 | data, model, like, would, using | model, train, work, data, result |
| 2 | 977 | like, would, data, get, i'm | job, learn, start, year, project |
| 3 | 1,992 | code, new, using, data, like | jimmy, kimmel, trump, fcc, aaai |
| 4 | 432 | interview, anyone, intern, swe, got | interview, intern, anyone, oa, swe |

Of the 15 words listed per group, the first step repeated 15 words in more
than one group; the final step repeats one ("work"). Full lists:
`results/keywords_before_after.csv`.

The first step counted raw words and ignored the word list used for grouping.
The final step uses the same words as the grouping. It ranks a word by the
number of posts in the group that hold it, times the logarithm of how much more
common it is there than in other posts.

**Number of groups.** It used to be picked by hand. Now the program tries 4 to
12, regroups random 80% samples of the posts, and takes the number whose
groups change least. Five won with a stability of 0.95 (1 is unchanged; the
next best was 0.81). See `results/group_counts.csv`.

**Outside check.** The groups match the subreddits the posts came from only
partly: 0.29 on a scale where 0 is chance and 1 is perfect (adjusted mutual
information). That is a weak match. Sorting the same posts only by whether they
have a body scores 0.34, because some subreddits have only titles. What improved
is that the result no longer hangs on the random seed. Over 30 seeds the first
version's grouping, with five groups, ranged from 0.11 to 0.30 (middle value
0.26); the final one stays between 0.289 and 0.294. The first version always used
the same seed, 42, which gives it 0.27.

## Run it

```bash
pip install -r requirements.txt
python -c "import nltk; nltk.download('stopwords'); nltk.download('wordnet')"
python cluster_posts.py --import-csv data/sample_posts.csv
python cluster_posts.py --train --min-df 2
python cluster_posts.py --classify "Which Python course should I start with?"
python -m pytest
```

`data/sample_posts.csv` holds 46 made-up posts, enough to see it work but not
to get good groups. `--min-df 2` is for this small file; leave it out for real
data. Posts are kept in one SQLite file, `reddit.db`. No database server is
needed.

To fetch real posts, copy `.env.example` to `.env`, fill in your own Reddit app
login and run `python scrape_posts.py`. `python cluster_posts.py --realtime 5`
then places new posts every five minutes. It does not fetch them itself.

## Limits

- Group 3 is a leftover group: 44% of the posts, four in five of them without
  a body. Its keywords name a few news stories, not one topic.
- Every text with at least one known word gets a group, even when it fits none.
- Training leaves out reposts and posts under three words. `--update` gives them
  a group as well, so the sizes shown after it add up to more: 4,943 posts in
  place of 4,541.
- The figures here come from one processor thread (`OMP_NUM_THREADS=1`). With
  other settings a few posts change groups (group 3 had 1,992 to 1,999) and the
  stability scores move by up to 0.04. Five groups won every time.
- The silhouette score is low for every number of groups (below 0.07), so the
  groups blend into each other.
- Not tested: fetching from Reddit, and reading text in images. The tests use
  a stand-in for Reddit.
- The posts themselves are not included, for the privacy of the people who
  wrote them.
- `models/` is a Python pickle. Only load one that you made.

## Team

Khang Nguyen was the main engineer. Tanya Charan and Nirali Modi worked on
design and testing, and often committed the team's work. `HISTORY.md` lists
the old commits.
