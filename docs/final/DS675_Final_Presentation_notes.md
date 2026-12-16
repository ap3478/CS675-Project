# DS675 Final Presentation: speaker notes

## 1. Learning models on the S&P 500 2026 dataset

Welcome. Over the term we asked five questions of one Kaggle dataset: daily prices for 232 current S&P 500 companies from 2000 to August 2026. This talk walks through each study, then pulls out what they agree on.

## 2. Five studies, one dataset

Each study asks a different question, but all use the same cleaned data and the same rule: test only on periods the model never saw.

## 3. The Kaggle LSTM looked perfect and predicted nothing

The only model previously published on this dataset is the author’s bidirectional LSTM. Our Milestone 2 review reproduced it. Its headline R² is automatic, and its evaluation lets test information leak in. Everything we did starts from fixing these three problems.

## 4. Four rules applied in every study

These rules are what makes our results trustworthy and different from the Kaggle notebook. They also explain why our numbers look modest: an honest test removes the artificial gains.

## 5. Every learned model beats chance in all 22 unseen years

An AUC of 0.516 sounds small, but it holds in every one of 22 test years, with t-statistics above 10. LightGBM only barely beats logistic regression on accuracy: it wins 13 of 22 years.

## 6. Trading costs take most of the edge

The prediction is real; the profit is not robust. Turnover is the problem, so reducing it matters more than a better model.

## 7. Same signal at one day; the steadiest model trades best

Logistic regression predicts best but trades too much. Random Forest’s predictions change less from day to day, so it pays less in costs. A shuffled K-fold, by contrast, overstated IC by 7 to 18%.

## 8. A few factors go a long way, and PCA beats the autoencoders

Factors learned on 2010 to 2018 explain almost exactly the same share of 2020 to 2026: the structure is stable. A linear autoencoder lands on PCA, so the comparison is fair. The nonlinear versions are worse at every size, and tanh worst because its units flatten out on big moves.

## 9. Not one sector or period: the autoencoder is worse almost everywhere

This is the extension question: is the average driven by one sector or one period? No. The gap is largest when markets do something new, which is exactly where a model trained on calmer years extrapolates badly.

## 10. Sectors are real, but blind grouping finds them only loosely

Sector membership is a strong pattern in returns, but 100 days of data can’t rebuild GICS sectors: the market factor dominates. Shorter windows match sectors better than longer ones.

## 11. Peers recover much of a stock’s day; a linear model does it best

The sector average alone correlates 0.64 with the hidden return. Ridge learns which peers matter for each stock, in and outside its sector. Big moves, usually company news, stay hard for every method.

## 12. Many plausible signals fail an honest baseline

These negative results matter: they show the evaluation is strict enough to reject ideas that look good at first sight.

## 13. Strong, stable, mostly linear co-movement, plus a thin edge

Five different angles, one picture. The returns share a lot, mostly in straight lines, and that structure is stable across decades. What’s left to predict is small, and turnover eats it.

## 14. What to read carefully, and what we would do next

The leading results survive these caveats, with t-statistics above 10, but small differences between models do not. The biggest practical gain would come from trading less, not from a bigger model.

## 15. takeaways

Close here and take questions. Everything shown is reproducible from the repository: each study has a notebook, a script, an executed run and a write-up.
