# Decision records and risk register

## DR-1: Exclude prep_time_min from the ETA features
- **Context:** prep_time_min is the actual kitchen time, which is only known after the food is cooked. Using it would leak information that does not exist when the estimate is shown.
- **Decision:** use the restaurant's average prep time (avg_prep_min) instead, and keep rider_load, which is known when the estimate is computed.
- **Consequence:** the model cannot beat the noise of real kitchen times, but it is honest in testing and the API does not need prep time in the request.

## DR-2: Serve the logistic regression for cancellation risk
- **Context:** the five approaches tied on PR-AUC (0.265 for the logistic regression against 0.264 for XGBoost,  of a fold a gap of 0.0007 against a fold standard deviation of 0.035). The neural network scored a PR-AUC of 0.283 against 0.336 and cost INR 5,569 against 5,393 per 1,000 orders.
- **Decision:** serve the logistic regression with the cost-based threshold. XGBoost is only used to compute SHAP explanations.
- **Consequence:** the model is easy to explain, tiny and fast, and the neural network stays a challenger. We give up possible gains from a more complex model.

## DR-3: Choose the cancel-risk threshold by business cost, not 0.5
- **Context:** a missed cancellation costs INR 120 and a needless confirmation costs INR 15, so errors are not equal.
- **Decision:** sweep thresholds on out-of-fold training predictions and use the cheapest, 0.11.
- **Consequence:** on the test set the cost fell from INR 7,218 to 5,393 per 1,000 orders and recall rose from 0.09 to 0.55, at the price of 300 needless confirmations among 2,235 completed orders.

## DR-4: Refuse support questions below a similarity of 0.25
- **Context:** the assistant must not invent answers. The threshold sweep gave the best combined rate at 0.25.
- **Decision:** use the hybrid retriever with the cross-encoder, and refuse when the top dense similarity is below 0.25.
- **Consequence:** all real golden questions are answered, but some near-domain questions (for example delivery to London) get an invented answer, and the small Qwen model sometimes misreads a correct policy.

## DR-5: Store no identifiers in prediction logs
- **Context:** logs are needed for monitoring but customer data should not leak.
- **Decision:** log only timestamp, model version, endpoint, prediction, confidence and latency; never the request body, customer_id or order_id.
- **Consequence:** we cannot trace one customer's prediction later, but there is nothing sensitive to leak.

## Risk register

| Risk | Likelihood | Impact | Mitigation |
|---|---|---|---|
| Distance missing in a request gives a poor ETA (RMSE about 14 minutes) | Medium | Medium | The API requires distance_km; show a wide range if it is ever missing |
| Data drift (distance or weather mix changes) | Medium | High | PSI and KS monitoring; retrain if PSI above 0.2 twice in a row |
| Prompt injection that the keyword and model checks miss | Medium | High | Two-level input guard, output guard, human review of flagged chats |
| The small language model gives a wrong policy answer | High | Medium | Similarity guard, show the source policy, escalate to support |
| The judge model is too generous | High | Low | Compare with human grades; do not use the judge alone |
| Fairness gaps hidden by few cancellations per city | Medium | Medium | Report counts, recheck with more data before acting |
| A pickled model file is loaded from an untrusted source | Low | High | Only load files built by our own pipeline; check the SHA-256 hash |
| Synthetic data does not match real behaviour | High | High | Validate on real data before any production use |