# Job triage: prompt v2 on held-out set

40 held-out examples, positive label `bid`.

## Headline

| Metric | Value |
| --- | --- |
| Precision on `bid` | 72.7% |
| Recall on `bid` | 100.0% |
| F1 | 84.2% (95% CI 69.2%–95.0%) |
| Accuracy | 85.0% |

## Confusion matrix (rows = human, columns = model)

| human \ model | bid | skip |
| --- | --- | --- |
| bid | 16 | 0 |
| skip | 6 | 18 |

## Where it disagrees, by human reason

| Reason category | Examples | Wrong | Error rate |
| --- | --- | --- | --- |
| too_much_competition | 6 | 6 | 100.0% |
| budget_too_low | 6 | 0 | 0.0% |
| client_red_flags | 6 | 0 | 0.0% |
| niche_match | 8 | 0 | 0.0% |
| outside_skills | 6 | 0 | 0.0% |
| strong_fit | 8 | 0 | 0.0% |

## Sample disagreements

- **job-017** human `skip` (too_much_competition), model `bid`: Need help with Airflow migration. Fixed budget $1000. Client: payment verified, 4.8 rating, 12 hires. Proposals: 50+.
- **job-021** human `skip` (too_much_competition), model `bid`: Need help with computer vision defect detection. Fixed budget $600. Client: payment verified, 4.8 rating, 12 hires. Proposals: 50+.
- **job-027** human `skip` (too_much_competition), model `bid`: Need help with model serving on SageMaker. Fixed budget $1000. Client: payment verified, 4.8 rating, 12 hires. Proposals: 50+.
- **job-074** human `skip` (too_much_competition), model `bid`: Need help with computer vision defect detection. Fixed budget $1000. Client: payment verified, 4.8 rating, 12 hires. Proposals: 50+.
- **job-075** human `skip` (too_much_competition), model `bid`: Need help with Airflow migration. Fixed budget $600. Client: payment verified, 4.8 rating, 12 hires. Proposals: 50+.
