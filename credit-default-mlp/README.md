# Who's Going to Miss a Payment? Credit Card Default Predictor

Predicting which credit card customers will default next month with an MLP neural network, then choosing
a decision threshold based on what each kind of mistake costs a lender. Built for INFO 4604 at CU Boulder.

**Write-up:** https://PranavM06.github.io/credit-default-mlp/

**Result:** the tuned MLP reaches a test ROC-AUC of 0.777 and PR-AUC of 0.552, beating logistic regression
(0.759 / 0.491) and roughly tying XGBoost (0.781 / 0.551). With a cost-based threshold of 0.15 it catches
79% of defaulters (vs 36% at 0.5) and lowers total cost on the test set by 24%.

## Files
| File | What it is |
|---|---|
| `credit_default_mlp.ipynb` | Full analysis: cleaning, feature engineering, MLP, tuning, evaluation, threshold choice |
| `UCI_Credit_Card.csv` | Source data (Kaggle: Default of Credit Card Clients Dataset, originally from UCI) |
| `docs/` | The project web page (served by GitHub Pages) |

Every chart on the page is saved by the notebook into `figures/`; copy them into `docs/assets/` after a re-run.

## Run it
```
pip install -r requirements.txt
jupyter notebook credit_default_mlp.ipynb
```
Takes about 6 minutes on a CPU (most of it is the hyperparameter grid search).
