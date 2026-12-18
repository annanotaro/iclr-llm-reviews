# Before and After ChatGPT: Have vocabulary, agreement, and scoring consistency of ICLR Peer Reviews changed?

Repository: [annanotaro/iclr-llm-reviews](https://github.com/annanotaro/iclr-llm-reviews)

Team: Anna Notaro, Maximilian Hemmann, Lily Heisig, Marko Hlavatý
Data Literacy, University of Tübingen, winter semester 2026/27.

Preregistration written on 18 December 2026

## 1 Introduction

### 1.1 Question

ChatGPT was released on 30 November 2022. We study every public ICLR review written before ChatGPT (ICLR 2018-2023) and compare them with the public reviews written after it (ICLR 2024-2026). We ask:

- **RQ1:** Did the vocabulary of ICLR reviews shift towards LLM typical language after ChatGPT, beyond the pre-existing trend?
- **RQ2:** What is the relationship between LLM-like language in peer reviews and agreement among reviewers of the same paper, and how does this relationship change over time?
- **RQ3:** Have confidence scores changed over time and with LLM use?
- **RQ4:** Have ICLR reviews become more semantically uniform within and across paper topics since ChatGPT's release?

> **Disclaimer:** We are not trying to describe a causal relationship between LLM use and reviews. Our study aims at studying how these changed together, for example that reviews written after ChatGPT use more "typical LLM words", or that reviews with more LLM words agree less with co-reviewers. It does not show that LLMs caused the change, since with an observational study we cannot separate this effect from other things that might have changed since LLMs became available.

### 1.2 Background

The volume of submissions to major machine learning conferences has increased substantially over the last years, not least because of LLMs. ICLR, for instance, saw a 47% increase in submissions in 2024, and a 61% increase in 2025 (Thakkar et al., 2025). However, the number of available peer reviewers is not growing at the same rate, which puts pressure on the peer review system. It is perhaps unsurprising, then, that some analyses find an increasing rate of estimated LLM use in peer reviewing (Liang et al., 2024; Russo et al., 2025; Emi, 2025; Shen & Wang, 2026), with LLM use estimates between 7-15% for ICLR 2024, and around 20% for ICLR 2025. Due to the importance of peer review for the curation of scientific knowledge, some authors have raised concerns about automating this process (e.g. Baumann et al., 2026). Some studies find that LLM reviews are less diverse in opinion (Baumann et al., 2026; Gusev, 2026) and vocabulary (Liang et al., 2024), as well as more likely to give higher ratings and accept papers (Russo et al., 2025). Such developments in the review process have severe implications for scientific practice and could undermine scientific credibility in the long term. At the same time, LLMs continue to develop and conferences respond, e.g. by updating their policies (https://iclr.cc/FAQ/LLM), thus much has changed since initial studies on the topic have come out. Hence, our research aims to further investigate the influence of LLM assistance on the review process, both by extending existing research along further dimensions of analysis, and by studying these trends over time up to the present, to see how LLMs have continued to influence peer review.

## 2 Data

### 2.1 ICLR Reviews

Our main source is the public OpenReview API, accessed with openreview-py (code in `src/`). We use ICLR 2018-2026 for development and ICLR 2027 as a held-out test year. ICLR publishes every submission (accepted or rejected) with all reviews, ratings, self-reported confidence, author responses and decisions.

Reviews and author notes on ICLR OpenReview carry a CC BY 4.0 licence.

Some notes on the data:

- Reviewers are anonymous and identified per paper only. The same reviewer is not identifiable across different papers
- OpenReview overwrites reviews during the discussion phase so we only see the final version.
- In ICLR 2025, the conference itself ran a randomized experiment. An AI agent built on several LLMs gave a randomly selected subset of reviews optional feedback on how to make them more informative, clear and actionable, while a control group received none. Reviewers were free to ignore it, and 26.6% of the reviewers who received feedback updated their review ([ICLR blog, 15 April 2025](https://blog.iclr.cc/2025/04/15/leveraging-llm-feedback-to-enhance-review-quality/)). Some 2025 reviews may therefore contain LLM-influenced wording that does not come from reviewers' own LLM use, which could inflate our 2025 LLM measures and change agreement between reviewers. We therefore report every result with and without 2025.
- In ICLR 2026, an OpenReview security incident exposed reviewer identities, and review texts and scores were reset to their state at the start of the discussion period. Scores in 2026 are therefore closer to pre-rebuttal than in other years, and we report results with and without 2026.
- The review rating scale changed between years
- Reviews of desk-rejected papers do not exist and some withdrawn papers might lack public reviews. We will report how many papers fall in each category per year

### 2.2 LLM-Generated Reviews

To build the LLM measures we use the IntelLabs AI-Peer-Review-Detection-Benchmark (Hugging Face), which pairs human reviews with LLM-written reviews of the same ICLR and NeurIPS papers, generated by five model families (GPT-4o, Claude, Gemini, Qwen, Llama). We use only papers submitted before 2023, so the human reviews are certainly human-written. We additionally use GenReview (Demetrio et al., 2025), whose GPT-4o reviews were generated with a different tool and prompts, also restricted to papers submitted before 2023 (truncated reviews are excluded).

NeurIPS and ICML are out of scope. They publish reviews mainly for accepted papers, so their data are a sample selected on the outcome.

## 3 Methodology

### 3.1 Preprocessing

- One review is the concatenation of all its free-text fields, with form headings removed.
- Ratings are standardised within each year ($z$-scores), because the rating scale changed. Analyses that need raw ratings use only ICLR 2022 to 2025, which share the scale $(1, 3, 5, 6, 8, 10)$.
- For RQ2, only papers with at least 3 reviews are used.

### 3.2 LLM Detection

Other studies investigating LLM use in ML conference peer reviews have suggested various methods for detecting LLM use in peer review texts: Russo et al. (2025) use existing open and closed source LLM detectors; others create their own classifier, e.g. Shen & Wang (2026) train a Longformer to detect AI content in reviews. Liang et al.'s (2024) methodology is also noteworthy: Rather than classifying individual reviews, they apply an MLE framework to the corpus of reviews of an entire year. If $\alpha$ is the share of LLM-written sentences in a corpus, the distribution of sentences can be written as $(1-\alpha)P(x)+\alpha Q(x)$, with $P(x)$ as the distribution of sentences in human-written reviews and $Q(x)$ the distribution of sentences in AI-written reviews. Maximising the log-likelihood of this distribution with respect to $\alpha$ gives the share of LLM-written sentences that best explains the corpus. $P$ and $Q$ are estimated based on corpora of LLM-generated and human reviews, with sentences embedded as the set of tokens in each sentence. Liang et al. show that this method outperforms their own BERT-based classifier and existing detectors. It is also robust to LLM-proofreading: When the authors used LLMs to lightly edit human reviews, their MLE scores rose only slightly, to a level far below the MLE LLM score for ICLR 2024, showing that the use of LLMs for proofreading does not alone explain the prevalence of LLM-like sentences in ICLR reviews.

To build our LLM detector, we will compare the performance of various methods. We will experiment with simple classifiers first, such as logistic regression or a decision tree.

We will also implement Liang et al.'s MLE method, adapting it to predict a score per review rather than a score per corpus, to fit our subsequent analysis. Another possible change to their methodology is to change the embedding to something more complex than the set of tokens for each sentence. The set of tokens per sentence captures the vocabulary of a sentence rather than structure or semantics. Since LLMs have become more capable, it is plausible that their vocabularies may have become more diverse, such that structure and semantics play a larger role in what distinguishes human from LLM-generated prose.

### 3.3 RQ1

For each year $t$ we estimate the share $\alpha_t$ of LLM-generated text with the maximum likelihood method of Liang et al. (2024):

$$
\hat\alpha_t=\arg\max_{\alpha\in[0,1]}\sum_{s\in S_t}\log\big[(1-\alpha)\,P(x_s)+\alpha\,Q(x_s)\big],
$$

where $S_t$ is the set of review sentences of year $t$, $x_s$ is the set of tokens of sentence $s$, and $P$ and $Q$ are the probabilities of sentence $s$'s word-occurrence pattern under human-written and LLM-written text, estimated from the pre-2023 benchmark reviews.

#### Hypothesis and Test

There is one confirmatory test, run one-sided at $\alpha = 0.05$. All tests for RQ2, RQ3 and RQ4 are exploratory.

**Hypothesis 1: RQ1**

On the yearly estimates for 2018 to 2026 we fit

$$
\hat\alpha_t=\beta_0+\beta_1\,(t-2018)+\beta_2\,\mathbb{1}[t\ge 2024]+\varepsilon_t
$$

and test $H_0: \beta_2 \le 0$ against $H_1: \beta_2 > 0$ with the OLS $t$-test (6 degrees of freedom). We report $\hat\beta_2$ with its 95% confidence interval. As placebo checks we fit the same model with a break at 2020, 2021 and 2022 on the pre-ChatGPT years only (2018 to 2023), where we expect no break. As a robustness check we refit without 2025 and without 2026 (see Data notes).

### 3.4 RQ2

For each review, we compute its LLM score obtained using the methodology described in Section 3.2 and its disagreement with the other reviewers of the same paper. We measure disagreement as the absolute difference between the rating given by a reviewer and the mean rating given by the remaining reviewers of the paper.

$$
D_{ip}=\left|r_{ip}-\frac{1}{n_p-1}\sum_{j\neq i}r_{jp}\right|
$$

Here, $r_{ip}$ denotes the rating given by reviewer $i$ to paper $p$, and $n_p$ denotes the number of reviews for that paper.

We fit a linear regression to predict disagreement based on the LLM score. We consider two alternative models. In the first model, we use a common intercept for all papers.

$$
D_{ip}=\omega_0+\omega_1 L_{ip}+\varepsilon_{ip}
$$

In the second model, we allow the intercept to differ for each paper.

$$
D_{ip}=\omega_{0,p}+\omega_1 L_{ip}+\varepsilon_{ip}
$$

Here, $L_{ip}$ is the LLM score of the review, $\omega_0$ is the common intercept and $\omega_{0,p}$ is the intercept specific to paper $p$. We estimate a 95% confidence interval for the regression coefficient in each model by bootstrapping over papers, keeping all reviews of each sampled paper together.

We fit the regression separately for each year to study whether the strength and direction of the relationship change over time. One possible explanation for such changes could be the gradual adoption of LLMs among reviewers. As LLMs become more widely used, the relationship between LLM-like language and disagreement with other reviewers may also change.

We repeat the analysis using different LLM detectors. A detector trained on GenReview may primarily recognise language characteristics associated with GPT-4o, while a detector trained on the IntelLabs dataset may capture characteristics of a broader range of models released in 2024. We also consider using an existing classifier trained independently of our datasets, which may generalise differently across model generations. By comparing the results of these detectors over time, we investigate whether the observed relationship depends on the choice of detector and the language characteristics it captures.

As a negative control, we repeat the analysis on reviews from 2022 and 2023 to see whether a similar relationship existed before ChatGPT was released.

We hypothesise that there is a relationship between the LLM score of a review and its disagreement with the other reviewers of the same paper. We do not assume that reviews with higher LLM scores agree more or less with the other reviews.

$$
H_0: \quad \omega_1=0
$$

$$
H_1: \quad \omega_1\neq0
$$

We perform a two-sided hypothesis test and report the estimated regression coefficients with their 95% confidence intervals. A positive coefficient suggests that reviews with higher LLM scores agree less with other reviews, while a negative coefficient suggests the opposite.

We also investigate whether the strength and direction of this relationship change over time and whether these changes are consistent across different LLM detectors. Since the LLM scores capture similarity to language generated by LLMs rather than actual LLM use, we cannot attribute the observed relationships directly to the use of LLMs by reviewers.

We repeat the analysis on the held out ICLR 2027 dataset using the same methodology and LLM detectors without further tuning. This allows us to investigate whether the same relationships between LLM scores and reviewer disagreement are observed in 2027. Given the potential changes in both review language and the ability of our detectors to recognise it, we do not make a directional prediction about this relationship in 2027.

### 3.5 Research Question 3: Have confidence scores changed over time and with LLM use?

To address this question, we first visualise confidence scores over time and fit a regression to see if there is an underlying trend that correlates with the dissemination of LLMs beginning in late 2022. Then, we investigate the correlation between the LLM score and reviewer confidence. We perform a two-sided hypothesis test at 5% significance with the null hypothesis that confidence scores do not change with LLM use. We perform permutation testing to determine the rejection region. Because reviews of the same paper are not independent, we shuffle LLM scores only among the reviews of the same paper, never across papers.

Finally, we also interrogate the relationship between distance from the consensus and confidence, with and without LLM use. Per paper, we determine the consensus of the reviews as the average score. For 2026, only the pre-rebuttal scores are available. We use Kargaran et al.'s (2025) analysis of how scores change pre- and post-rebuttal in ICLR to estimate the error introduced by considering pre-rebuttal scores only. We separate high-LLM-score-reviews from low-LLM-score-reviews and test if the confidence is correlated in the two groups in the same way with distance from the consensus, again two-sided at 5% significance. We think that in general, reviewers who are further away from the consensus might have lower confidence in their reviews, but that LLMs could either increase their confidence through sycophancy, or weaken their confidence, if LLMs themselves are more aligned with the consensus. A limitation of this approach is that the consensus estimate is very noisy, since there are few reviews per paper.

### 3.6 RQ4

We want to measure semantic similarity between reviews over time. We do this by using an embedding model to capture the semantics of each review, and mean pairwise cosine similarity across different papers as our similarity measure. Mean pairwise cosine similarity is unbiased with respect to $N$, where $N$ is the number of papers submitted to ICLR in a given year. To estimate uncertainty, we compute 95% confidence intervals by bootstrapping over papers. The choice of the embedding model is still open and subject to experiments, but we definitely need an open-weights long-context model for long reviews. Open to decide if done: check robustness with a second embedding model.

#### The problem of topic shifts

Embeddings encode both the topic of a paper and how the review is written. If 45% of papers in 2026 are about LLMs, their reviews will naturally have higher similarity than in a year where topics were spread more evenly. We address this by embedding the paper abstracts across all years (queried from OpenReview) and clustering them via spherical k-means to obtain topic clusters (how to choose the number of clusters $k$ is open, maybe we can use the call for paper topics of ICLR to inform $k$). This way we can control for topics and we keep topic assignments independent of review style.

#### Calibration on ground-truth reviews

First, we verify that the embedding model actually separates human diversity from AI convergence. We embed pre-2023 human reviews and the paired LLM reviews from our benchmark dataset, and compute cross-paper mean pairwise cosine similarity for Human-Human, Human-AI, and AI-AI pairs (both within-topic and cross-topic): we take a review $r_1$ of paper $x$ in topic $t$ and compare its embedding to a review $r_2$ of a different paper $y$ either from the same topic $t$ (within-topic) or from a different topic $T \setminus \{t\}$ (cross-topic, which isolates topic-independent boilerplate).

#### Tracking homogeneity over time

Next, we compute within-topic and cross-topic mean pairwise cosine similarity across different papers for each year of our ICLR dataset (2018–2026, with 2027 held out). For the conference-wide within-topic average, we weight clusters by their fixed pre-2023 topic shares so growing subfields do not skew the yearly trend. This lets us track how review similarity evolves over time. As a control for paper-level homogenization, we track yearly abstract similarity in parallel and mark review-form change years on all trend plots. If similarity rises between reviews while abstracts stay flat, this points toward reviewer convergence rather than more uniform papers. As with the other RQs, we report trends with and without 2025 and 2026.

#### Linking homogeneity to the LLM detector

Finally, we use our LLM detector to examine whether LLM-like reviews drive any increase in homogeneity. Simply dropping reviews flagged as LLM-written and recomputing similarity would introduce filtering bias, since removing a non-random subset of points changes the spread of an embedding space. Instead, we approach this as follows: Within each year (holding the review form of ICLR years constant), we compute each review's semantic centrality, its mean cosine similarity to reviews of other papers in the same topic cluster, and check whether higher LLM scores correlate with higher centrality. We run the same check on pre-ChatGPT years (2022–2023) as a negative control.

## 4 Limitations and ethics

### 4.1 Known limitations

- Detectors are trained on specific model versions, while reviewers used others and often only polished their own text. This likely leads us to underestimate LLM involvement.
- Without reviewer identities we cannot control for reviewer traits such as seniority or native language, which could drive both LLM use and disagreement.
- Measurement error in the LLM score biases slopes towards zero, so a null result in RQ2 is not evidence of no effect.
- Yakura et al. (2024) find that the diffusion of LLM-generated text in our culture is causing people to speak more like LLMs, e.g. in podcasts. This casts doubt on the reliability of LLM detectors, which could lead us to overestimate it.

### 4.2 Ethics

We use only data released through the official public OpenReview API. We do not use the reviewer identities leaked in the November 2025 incident (ICLR 2026), and we do not single out individual reviewers or papers. Results are reported in aggregate.

## 5 Repository layout

- `README.md` is this preregistration.
- `analysis_log.md` records every decision and deviation after the preregistration, with dates.
- `src/` holds the scraping and analysis code.
- `data/` holds the raw data, which is not committed. Only the hash of the ICLR 2027 file is committed.

## References

- Baumann, J., Pei, J., Koyejo, S., & Hovy, D. (2026). Position: Stop automating peer review without rigorous evaluation. Proceedings of the 43rd International Conference on Machine Learning, PMLR 306, 169349–169380. https://proceedings.mlr.press/v306/baumann26a.html
- Demetrio et al. (2025). Gen-Review: A Large-scale Dataset of AI-Generated (and Human-written) Peer Reviews. arXiv:2510.21192.
- Emi, B. (2025, November 18). Pangram predicts 21% of ICLR reviews are AI-generated. Pangram.com. https://www.pangram.com/blog/pangram-predicts-21-of-iclr-reviews-are-ai-generated
- Gusev, I. (2026). Twice-told critiques: Claim-level homogenization of peer review in the LLM era. In arXiv [cs.CL]. https://arxiv.org/abs/2611.26286
- ICLR (2025). Leveraging LLM feedback to enhance review quality. ICLR blog, 15 April 2025. https://blog.iclr.cc/2025/04/15/leveraging-llm-feedback-to-enhance-review-quality/
- Kargaran, A. H., Nikeghbal, N., Yang, J., & Ousidhoum, N. (2025). Insights from the ICLR peer review and rebuttal process. In arXiv [cs.CY]. https://doi.org/10.48550/arXiv.2511.15462
- Liang et al. (2024). Monitoring AI-Modified Content at Scale: A Case Study on the Impact of ChatGPT on AI Conference Peer Reviews. arXiv:2403.07183.
- Russo, G., Horta Ribeiro, M., Davidson, T. R., Veselovsky, V., & West, R. (2025). The AI review lottery: Widespread AI-assisted peer reviews boost paper scores and acceptance rates. Proceedings of the ACM on Human-Computer Interaction, 9(7), 1–28. https://doi.org/10.1145/3757667
- Shen, S., & Wang, K. (2026). Detecting AI-generated content in academic peer reviews. In arXiv [cs.CL]. https://doi.org/10.48550/arXiv.2602.00319
- Thakkar, N., Yuksekgonul, M., Silberg, J., Garg, A., Peng, N., Sha, F., Yu, R., Vondrick, C., & Zou, J. (2025). Can LLM feedback enhance review quality? A randomized study of 20K reviews at ICLR 2025. In arXiv [cs.AI]. https://doi.org/10.48550/arXiv.2504.09737
- Yakura, H., Lopez-Lopez, E., Brinkmann, L., de la Serna, I., Kirfel, L., Gupta, P., Soraperra, I., Eisenmann, T. F., Wulff, D. U., & Rahwan, I. (2024). Empirical evidence of Large Language Model's influence on human spoken communication. In arXiv [cs.CY]. https://doi.org/10.48550/arXiv.2409.01754
- Yang, Wei and Pei (2025). Paper Copilot: Tracking the Evolution of Peer Review in AI Conferences. arXiv:2510.13201.
- Yu et al. (2025). Is Your Paper Being Reviewed by an LLM? Benchmarking AI Text Detection in Peer Review. arXiv:2502.19614. Dataset: huggingface.co/datasets/IntelLabs/AI-Peer-Review-Detection-Benchmark.
