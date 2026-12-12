![Review Sentiment · Streamlit · NLTK · scikit-learn](docs/assets/readme/hero.svg)

<p align="center">
  <a href="#quickstart"><strong>Quickstart</strong></a> &nbsp; · &nbsp;
  <a href="#trace-one-review"><strong>Walkthrough</strong></a> &nbsp; · &nbsp;
  <a href="app.py"><strong>Source</strong></a>
</p>

# Movie review sentiment

Type a movie review and choose **Analyze Sentiment**. The [Streamlit app](app.py) assigns one of two labels using an English stopword list, a fitted vectorizer and a random forest.

## Inside the text filter

The words sent to the vectorizer can differ from the words a reader notices. These examples show the input to the fitted vectorizer when using the standard NLTK English list.

| Review fragment | Text after filtering |
| --- | --- |
| `the cast was excellent` | `cast excellent` |
| `The cast was excellent` | `The cast excellent` |
| `not good` | `good` |

The filter tests exact words before vectorization. A capital letter can preserve a stopword, while removing a negation can change the apparent meaning. Use this pair of reviews to inspect preprocessing before interpreting a prediction.

## Quickstart

Run these commands from the repository root on macOS or Linux. In PowerShell, replace the activation line with `.\.venv\Scripts\Activate.ps1`.

### 1. Install dependencies

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install streamlit nltk joblib scikit-learn
```

### 2. Start the app

```bash
python -m streamlit run app.py
```

Use a trusted copy of the saved estimator and vectorizer.

NLTK needs network access to obtain its English stopwords on a fresh installation. Keep the two Joblib artifacts beside the app.

## Trace one review

![Review text → Vectorizer → Random forest](docs/assets/readme/workflow.svg)

Try `The cast was excellent but the ending felt rushed.` Then remove the second clause and compare the labels.

1. The app splits on whitespace and drops exact matches from the stopword list.
2. [vectorizer.joblib](vectorizer.joblib) converts the remaining words into the feature space expected by [Random_Forest.joblib](Random_Forest.joblib).
3. The app maps class 1 to **Positive** and the other result to **Negative**. A blank submission should produce a validation message.

The [training notebook](Main.ipynb) and [IMDB data](IMDB%20Dataset.csv) provide the context for the fitted pair. Changing the vectorizer independently can change the meaning of every input column. There is no neutral label for mixed reviews.

Created by [Tanuj Jain](https://github.com/TANUJ0751).
