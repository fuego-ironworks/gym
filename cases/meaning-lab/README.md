# Meaning Lab

Swap the subject and object in “students confuse teachers.” All four word-sum representations give the reversed sentence the same neighbors. Directed word pairs distinguish the two orders. Neither test evaluates a contextual model.

The offline browser offers 25 fixed headwords, ten pair comparisons and six controlled contrasts. The repository includes the source and constructed prompts. The large inputs and generated data stay outside version control. The [replay record](replay.tsv) identifies the local outputs by SHA-256.

## Repeat the study

Use Python 3.12.16 with numpy 2.3.5, scipy 1.17.0 and PyYAML 6.0.3 with LibYAML. From this directory run

    python build.py

This downloads three archives if absent, checks each SHA-256 digest, and builds results.json and Meaning-Lab.html. Open the HTML file offline. To render it again from an existing results.json, run `python pack.py`. Allow about 900 MB for downloads. Source URLs and required hashes are in build.py and the generated results.json. Put cached archives under those names if a host changes. Save a copy of results.json before rebuilding to compare runs. Different numerical libraries may introduce last-place differences. The template describes this particular study and has fixed captions, counts and menu labels. For other studies edit those too. All query tokens must occur in both sources.

For optional browser verification install the Python playwright package and its Chromium browser, or set CHROME to a compatible executable. Run python verify.py after rendering. The recorded replay used the saved results.json and pack.py. It did not fetch or recompute the upstream inputs. Verification checks both role reversals, recalculates all 1,248 neighbor scores from the exported rows and exercises the offline interface at 360 pixels wide.

## Reading the evidence

inputs.json holds exact constructed texts. A newline separates turns. No tone labels were assigned. results.json stores the inputs, tokens, top eight outputs, pair scores, source identities and supporting rows. Each pairs_out key joins two exact strings with |. Arrays for full, matched, counts and trim contain cosine, rank when applicable and maximum absolute coordinate difference. Order arrays contain two directed bigram histograms and their cosine. The order check can distinguish two permutations without telling who did what.

Raw target vectors are listed by spelling under raw. Other exported GloVe rows are unit vectors. counts contains raw sparse Brown rows for every displayed neighbor and query token. Entries link OEWN sense keys to nodes. Only a subset of relations is exported. GloVe and Brown rank words, while WordNet groups senses. For example, the two bank synsets 09236472-n and 08437235-n lead to different parent concepts. Neither corpus cosine by itself chooses a synset. Direct antonymy can coexist with close distributional similarity.

The fixed matched vocabulary controls which words may win, while corpus, preprocessing and training still differ. Removing frequent context columns leaves those words eligible as neighbors. Brown's five occurrences of confuse make that row particularly sensitive to individual sentences. The study makes no claim about how a contextual language model or a person interprets the exchanges.

## Sources

Stanford NLP, Pennington, Socher and Manning, GloVe (2014), glove.6B.50d.txt. https://nlp.stanford.edu/projects/glove/ and https://github.com/stanfordnlp/GloVe/blob/master/eval/python/distance.py . The implementation here uses its normalization and query exclusion convention after tokenization. The source data and derived vectors are excluded from this branch.

Francis and Kučera, Brown Corpus, NLTK distribution, 500 tagged documents. See brown/README in brown.zip.

McCrae et al., Open English WordNet, commit 31eff7383c1e4e23e795047ee6ffa5299cc21155. The builder groups extracts for display with selected fields and paths. Derived from Princeton WordNet. See OEWN-license.md and WNDB_License.txt for attribution and terms.
