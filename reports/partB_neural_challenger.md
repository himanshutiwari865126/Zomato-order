# Part B Stage 3 - Neural-network challenger

Architecture: 35 inputs, Linear(64)-BatchNorm-ReLU, Linear(32)-BatchNorm-ReLU, Linear(1). He initialisation. Parameters by formula **4609**, by `sum(p.numel())` **4609** (equal).

Loss: BCE with logits, positive weight 14.28. Adam (lr 0.001), batch 256, ReduceLROnPlateau (factor 0.5, patience 3), early stopping on validation PR-AUC (patience 8, cap 60). Validation: stratified 20% of training, seed 42. The preprocessing is the one fitted in Stage 2 on all training rows, as the brief requires, so validation rows influenced scaling (not labels).

## Epochs

| epoch | train_loss | val_pr_auc | lr |
|---|---|---|---|
| 1 | 1.2638 | 0.2019 | 0.001 |
| 2 | 1.1331 | 0.2412 | 0.001 |
| 3 | 1.0795 | 0.2586 | 0.001 |
| 4 | 1.0515 | 0.2721 | 0.001 |
| 5 | 1.0164 | 0.2745 | 0.001 |
| 6 | 0.9958 | 0.2907 | 0.001 |
| 7 | 0.9767 | 0.291 | 0.001 |
| 8 | 0.9546 | 0.2908 | 0.001 |
| 9 | 0.9355 | 0.2887 | 0.001 |
| 10 | 0.9259 | 0.2869 | 0.001 |
| 11 | 0.9134 | 0.2934 | 0.001 |
| 12 | 0.8923 | 0.2941 | 0.001 |
| 13 | 0.8737 | 0.2961 | 0.001 |
| 14 | 0.8661 | 0.2943 | 0.001 |
| 15 | 0.8509 | 0.2975 | 0.001 |
| 16 | 0.843 | 0.2839 | 0.001 |
| 17 | 0.824 | 0.2931 | 0.001 |
| 18 | 0.8053 | 0.2793 | 0.001 |
| 19 | 0.7937 | 0.2887 | 0.001 |
| 20 | 0.7772 | 0.2798 | 0.0005 |
| 21 | 0.764 | 0.2726 | 0.0005 |
| 22 | 0.759 | 0.2713 | 0.0005 |
| 23 | 0.7502 | 0.2747 | 0.0005 |

Early stopping triggered at epoch 23; best weights are from epoch 15. Reloading them into a fresh model reproduces the validation logits within 1e-6.

## Test comparison

| model | threshold | test_pr_auc | recall | precision | cost_inr_per_1000 |
|---|---|---|---|---|---|
| e_xgboost_weighted | 0.6 | 0.343 | 0.5541 | 0.2175 | 5474.5 |
| neural_mlp | 0.55 | 0.2902 | 0.6115 | 0.1853 | 5706.52 |

The tree threshold comes from training out-of-fold predictions; the network threshold from its validation predictions.

## Recommendation

Serve **e_xgboost_weighted**. PR-AUC 0.343 versus 0.290 for the network; cost INR 5474 versus 5707 per 1,000 orders (cheaper: e_xgboost_weighted). With only 157 test cancellations, small gaps may be noise. The tree model has exact SHAP explanations for operations, needs no PyTorch in the serving image, and has no epoch or learning-rate schedule to maintain. The network should replace it only if it wins clearly on later data.
