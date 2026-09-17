# Projet 12 : Détectez des faux billets avec R ou Python

![Statut](https://img.shields.io/badge/Statut-Valid%C3%A9-2ea44f)
![Charge](https://img.shields.io/badge/Charge-70h-blue)
![Domaine](https://img.shields.io/badge/Domaine-Machine%20Learning%20(classification)-informational)
![Formation](https://img.shields.io/badge/OpenClassrooms-Data%20Analyst-7451eb)
![Python](https://img.shields.io/badge/Python-3776AB)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B)

> Algorithme de détection automatique de faux billets à partir de six dimensions géométriques, quatre modèles comparés, régression logistique retenue et application de détection livrée (Streamlit et terminal).
>
> Projet validé en soutenance le 10 septembre 2026.

## Contexte
Senior Data Analyst en mission pour l'ONCFM (Organisation nationale de lutte contre le faux-monnayage). Une machine consigne six dimensions géométriques pour chaque billet analysé. À partir d'un jeu de 1 500 billets (1 000 vrais, 500 faux), la mission consiste à construire un algorithme capable de différencier les vrais et les faux billets, puis à l'exposer dans une application utilisable par les opérateurs, avec un délai imposé d'un mois.

## Objectifs
- Utiliser un modèle d'apprentissage supervisé pour réaliser une prédiction.
- Entraîner un modèle d'apprentissage non supervisé pour exploiter les données.

## Démarche
1. Analyse exploratoire : distributions par classe, tests de Welch, tailles d'effet (d de Cohen de 3,4 pour la longueur, 2,7 pour la marge basse), corrélations et facteurs d'inflation de la variance (tous inférieurs à 2,2, les six variables sont conservées).
2. Traitement des 37 valeurs manquantes de `margin_low` (2,47 %) par imputation par régression linéaire sur les cinq autres dimensions (R² ajusté 0,476, résidus sans structure).
3. Analyse en composantes principales (F1 + F2 = 60,2 % de la variance, classes quasi linéairement séparables) et K-Means non supervisé (k = 2, silhouette 0,343, pureté des clusters 98,6 % et 98,0 %).
4. Méthodologie supervisée sans fuite : split stratifié 80 / 20, standardisation ajustée sur le seul jeu d'entraînement, validation croisée 5-fold pour les hyperparamètres, évaluation finale sur le jeu de test.
5. Quatre modèles comparés : régression logistique, k plus proches voisins (k = 13 par GridSearchCV), random forest (300 arbres) et K-Means par ses centroïdes ; courbes ROC et arbitrage du seuil de décision selon le coût des erreurs.
6. Application de détection : version tableau de bord Streamlit et version terminal, qui rechargent le pipeline sauvegardé en joblib et rendent les mêmes verdicts.

## Résultats clés
| Modèle | Accuracy | Précision | Rappel | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Régression logistique (retenue) | 0,990 | 0,990 | 0,995 | 0,993 | 0,9995 |
| KNN (k = 13) | 0,987 | 0,985 | 0,995 | 0,990 | 0,9994 |
| Random forest | 0,990 | 0,990 | 0,995 | 0,993 | 0,9991 |
| K-Means centroïdes | 0,987 | 0,990 | 0,990 | 0,990 | 0,9992 |

- Régression logistique retenue pour sa performance, son interprétabilité (la longueur pousse vers « vrai », les marges vers « faux »), sa stabilité (validation croisée 5-fold : F1 0,9945, écart-type 0,0024) et son coût d'inférence.
- Porter le seuil de décision à 0,69 intercepte 100 % des faux billets du jeu de test, au prix de deux contrôles manuels supplémentaires : le levier est documenté, l'arbitrage revient à l'ONCFM.
- Démonstration sur `billets_production.csv` : trois faux billets détectés et deux vrais validés, avec des probabilités très tranchées.

## Livrables
| Fichier | Format | Description |
|---|---|---|
| `Lippens_Charles_1_Notebook_analyse_082026.ipynb` | Notebook (+ .pdf) | Ensemble des traitements : exploration, imputation, ACP, K-Means, quatre modèles, évaluation, choix final |
| `Lippens_Charles_2_Application_082026.py` | Python (Streamlit) | Application de détection dans le navigateur : dépôt d'un CSV, meilleur modèle sélectionné automatiquement, verdicts et probabilités, graphiques, comparaison des quatre modèles, seuil réglable, résultats téléchargeables |
| `Lippens_Charles_2_Application_terminal_082026.py` | Python | Application terminal : mode fichier, mode arguments ou mode interactif, export CSV, seuil réglable, mode graphique |
| `Lippens_Charles_3_Presentation_082026.pdf` | PDF | Support de présentation (20 diapositives) |
| `modele_detection_billets.joblib` | joblib | Pipeline final sauvegardé : StandardScaler + LogisticRegression |
| `billets.csv`, `billets_production.csv` | CSV | Jeu d'entraînement (1 500 billets) et fichier de production de démonstration (5 billets) |
| `resultats.csv` | CSV | Verdicts et probabilités rendus sur `billets_production.csv` |
| `requirements.txt` | Texte | Environnement de référence (scikit-learn 1.6.1, streamlit 1.63.0, etc.) |

Livrables disponibles dans le dossier `CL_P12_detectez-des-faux-billets-avec-r-ou-python-1_2026-09-08T111910/Detection_faux_billets_Lippens_Charles` (également fournis en archive `.zip`).

## Lancer l'application
```bash
pip install -r requirements.txt

# version tableau de bord, tout se passe dans le navigateur
streamlit run Lippens_Charles_2_Application_082026.py

# version terminal, en repli sans navigateur
python Lippens_Charles_2_Application_terminal_082026.py --input billets_production.csv
python Lippens_Charles_2_Application_terminal_082026.py --seuil 0.69 --input billets_production.csv --output resultats.csv
```

## Compétences développées
- Apprentissage supervisé (classification, prédiction) et comparaison rigoureuse de modèles.
- Apprentissage non supervisé (K-Means) et réduction de dimension (ACP).
- Imputation par régression, protocole sans fuite d'information, validation croisée.
- Arbitrage du seuil de décision avec le métier.
- Industrialisation d'un script de prédiction et d'une application utilisateur.

## Outils et méthodes
`Python` · `pandas` · `scikit-learn` · `statsmodels` · `Régression logistique` · `KNN` · `Random forest` · `K-Means` · `ACP` · `Streamlit` · `joblib`

## Résultat
Projet **validé** (évaluateur Florian Guillet, 10 septembre 2026). Deux compétences validées : apprentissage supervisé (plusieurs méthodes, séparation apprentissage et test, prédiction du type de billet à partir de ses dimensions) ; apprentissage non supervisé (K-Means, forme des clusters évaluée). Points forts : livrables complets, notebook très bien commenté et lisible comme un rapport d'analyse ; en soutenance, test réussi sur le nouveau jeu de données et réponses pertinentes. Axe d'amélioration : lisibilité et convergence des informations dans la présentation (légendes des corrélations). Limites identifiées et pistes : jeu d'entraînement modeste et dérive possible des contrefaçons, probabilités non calibrées (calibration de Platt ou isotonique), détection d'anomalies pour les billets atypiques, monitoring de dérive et ré-entraînement périodique, industrialisation via FastAPI et Docker.

---

Projet réalisé dans le cadre du parcours certifiant **Data Analyst** d'OpenClassrooms.
Voir l'ensemble de mes projets sur [mon profil GitHub](https://github.com/CharlesLippensData).
