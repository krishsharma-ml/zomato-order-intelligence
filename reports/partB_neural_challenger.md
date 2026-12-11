

<!-- BEGIN architecture -->
# Part B Stage 3: neural-network challenger

Architecture: 31 inputs -> Linear(64) -> BatchNorm -> ReLU -> Linear(32) -> BatchNorm -> ReLU -> Linear(1). He (Kaiming) initialisation on the linear layers; BCE-with-logits loss with a positive-class weight of 14.28; Adam (lr 0.001); batches of 256; ReduceLROnPlateau (factor 0.5, patience 3) on validation PR-AUC; early stopping with patience 8 and a cap of 60 epochs. Inputs come from the same fitted preprocessing as the Stage 2 pipeline. Validation = stratified 20% of the training set (seed 42).

Parameter count by formula (linear layers + batch-norm scale and shift): 4353; by sum(p.numel()): 4353; asserted equal.

<!-- END architecture -->

<!-- BEGIN training -->
## Training log

| epoch | train_loss | val_pr_auc | learning_rate |
|---|---|---|---|
| 1 | 1.3597 | 0.1867 | 0.001000 |
| 2 | 1.1695 | 0.2322 | 0.001000 |
| 3 | 1.1148 | 0.2433 | 0.001000 |
| 4 | 1.0787 | 0.2617 | 0.001000 |
| 5 | 1.0472 | 0.2723 | 0.001000 |
| 6 | 1.0241 | 0.2876 | 0.001000 |
| 7 | 1.0065 | 0.2898 | 0.001000 |
| 8 | 0.9804 | 0.2872 | 0.001000 |
| 9 | 0.9683 | 0.2975 | 0.001000 |
| 10 | 0.9520 | 0.2972 | 0.001000 |
| 11 | 0.9440 | 0.3006 | 0.001000 |
| 12 | 0.9305 | 0.2813 | 0.001000 |
| 13 | 0.9124 | 0.2934 | 0.001000 |
| 14 | 0.8982 | 0.2887 | 0.001000 |
| 15 | 0.8868 | 0.2894 | 0.001000 |
| 16 | 0.8748 | 0.2799 | 0.000500 |
| 17 | 0.8667 | 0.2838 | 0.000500 |
| 18 | 0.8634 | 0.2778 | 0.000500 |
| 19 | 0.8569 | 0.2822 | 0.000500 |

Early stopping triggered at epoch 19; best epoch 11 (validation PR-AUC 0.3006). The best weights were saved with torch.save(model.state_dict(), 'models/cancel_mlp.pt'), reloaded into a freshly built model, and the validation logits matched within 1e-6 (asserted).

<!-- END training -->

<!-- BEGIN comparison -->
## Comparison on the test set

Both thresholds follow the Stage 2 rule (lowest expected cost): the logistic regression uses the saved threshold from out-of-fold training predictions; the network's threshold was chosen on its validation predictions. The test set was used only to report these figures.

| model | threshold | pr_auc | recall | precision | cost_inr_per_1000 |
|---|---|---|---|---|---|
| Logistic regression (Stage 2) | 0.1100 | 0.3358 | 0.5541 | 0.2248 | 5392.9766 |
| Neural network (MLP) | 0.6600 | 0.2831 | 0.5096 | 0.2273 | 5568.5619 |

<!-- END comparison -->


## Recommendation
I would serve the logistic regression. On the same test orders it has a higher PR-AUC which is0.336 against 0.283 and a lower cost that is INR 5,393 against 5,569 per 1,000 orders, so the neural network is not better. The logistic regression is also easy to explain: each feature has a weight, so operations can see why an order was flagged, and its probabilities are directly usable with the cost threshold of 0.11. The network's threshold of 0.66 comes from class weighting, so its scores are not real probabilities.
 For operating the cost, logistic regression is a tiny file that predicts in microseconds, while the network needs PyTorch, which makes the service heavier. I would keep the network as a challenger and revisit it if the data grows.