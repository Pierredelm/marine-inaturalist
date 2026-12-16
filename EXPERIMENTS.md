# Journal d'expériences

> Une ligne par run. Toujours noter : commit, config, dossier du run, score de validation **et** score Kaggle public.
> Les `?` sont à compléter avec Pierre (run lancé depuis son poste).

Référence : CNN du prof = **0.47747** (public). Cible : battre le prof, puis viser le haut du classement.

| # | Date | Auteur | Hypothèse / changement | Modèle & config clés | Données / budget | Val Macro-F1 | Kaggle public | Conclusion / suite |
|---|------|--------|------------------------|----------------------|------------------|--------------|---------------|--------------------|
| 1 | ? | Pierre | Baseline `convolutional_resnet`, 6 epochs | ConvNeXt maison, cluster.yaml | ? | ? | 0.01087 | Score quasi nul, cause à identifier |
| 2 | ? | Pierre | ConvNeXt + Logit-Adjusted CE (tau=0.75) + DropPath | idem + `logit_adjust_tau: 0.75`, `drop_path_rate: 0.15` | ? | ? | 0.01087 | Même score que #1 : à investiguer (labels ?) |
| 3 | ? | Pierre | « bigcnn » | ? (code non présent dans le dépôt) | ? | ? | 0.44864 | Sous le CNN du prof |
| 4 | ? | Pierre | ConvNeXt Logit-Adj CE, run long | cluster.yaml (lr 5e-4, wd 0.05, batch 128, 25 epochs prévus, résolution 224) | ~4-5 h GPU, ? images | 0.7128 (epoch 8) | **0.66884** | Bat le prof. Écart val/public à comprendre |

## À explorer (priorité décroissante)

1. Fine-tuning d'un backbone pré-entraîné (timm) — vérifier auprès du prof si des poids pré-entraînés sur iNaturalist sont autorisés.
2. Reprise du run #4 (`--resume`) jusqu'à convergence.
3. TTA (flip) + réglage post-hoc de tau + ensemble de checkpoints.
4. Ablations : tau (0 / 0.5 / 0.75 / 1.0), augmentations, résolution, quantité de données.
5. Modèle avec attention (cnn_transformer) comme exigence « from scratch » complémentaire.
