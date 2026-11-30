# Serenity & Velocity : analyse de risque et optimisation de portefeuilles

Projet de gestion de portefeuille réalisé dans le cadre du **MBA Finance & Data Performance (ESLSCA Paris)**, en équipe de 4.

**La question posée :** avec 2 milliards de dollars à investir sur 15 actifs (10 actions américaines et 5 ETF obligataires), comment construire un portefeuille **prudent** et un portefeuille **dynamique**, mesurer leur risque, puis optimiser leur composition ?

![Frontière efficiente du portefeuille Velocity](resultats/Velocity_frontiere.png)

---

## Résultats

Données journalières du 01/07/2024 au 07/11/2025 (338 jours de cotation).

| Indicateur | Serenity (prudent) | Velocity (dynamique) |
|---|---|---|
| Actifs | BND, HYG, IEF, LQD, TLT, PG, JNJ | MSFT, JPM, GOOGL, AMZN, META, NVDA, TSLA |
| Rendement annuel (poids égaux) | 3,7 % | 26,5 % |
| Volatilité annuelle | 7,4 % | 29,3 % |
| Ratio de Sharpe | 0,09 | 0,80 |
| Perte maximale (max drawdown) | -9,0 % | -28,4 % |
| **VaR 10 jours à 99 % sur 2 Md$** | **65 M$** | **251 M$** |
| Bêta CAPM (vs S&P 500) | 0,08 | 1,44 |
| **Sharpe après optimisation** | **0,71** | **1,10** |

**Ce qu'il faut retenir**
- **L'optimisation change tout pour Serenity** : à risque quasi identique (7,6 % de volatilité contre 7,4 %), le rendement passe de 3,7 % à 8,4 %. Le portefeuille à poids égaux était loin de la frontière efficiente.
- **Velocity est quatre fois plus risqué** : sa VaR atteint 251 M$, contre 65 M$ pour Serenity. Avec un bêta de 1,44, il amplifie les mouvements du marché d'environ 44 %.
- **La VaR glissante de Velocity a culminé à plus de 500 M$ en avril 2025**, au moment du choc de marché lié aux annonces de droits de douane américains : un risque invisible dans une VaR calculée une seule fois sur toute la période.

![VaR glissante de Velocity](resultats/Velocity_var_glissante.png)

---

## Méthode

1. **Rendements logarithmiques** journaliers pour chaque actif
2. **Mesures de risque par actif** : volatilité annualisée, VaR paramétrique à 10 jours et 99 %, bêta par rapport au Nasdaq
3. **Score de risque** : 70 % volatilité + 30 % bêta pour les actions, volatilité seule pour les obligations
4. **Construction des portefeuilles** : les 7 actifs les moins risqués forment Serenity, les 7 plus risqués forment Velocity
5. **Mesures des portefeuilles** : Sharpe (taux sans risque de 3 %), max drawdown, VaR, alpha et bêta CAPM
6. **Optimisation de Markowitz** (scipy) : frontière efficiente et portefeuille au Sharpe maximal, sans vente à découvert et avec **35 % maximum par actif**. Sans ce plafond, l'optimiseur concentre tout sur un ou deux titres.

---

## Lancer le projet

```bash
pip install -r requirements.txt
python analyse_portefeuille.py
```

Les données sont déjà fournies dans `data/`, donc aucune connexion n'est nécessaire. Le script génère :
- `resultats/` : graphiques, métriques par actif (CSV) et rapport complet (`rapport.md`)
- `web/index.html` : un tableau de bord à ouvrir dans le navigateur

Pour mettre à jour les prix : `python telecharger_donnees.py` (nécessite `yfinance`).

Les paramètres (actifs, montant, taux sans risque, plafond par actif) se modifient en haut de `analyse_portefeuille.py`.

```
portfolio-risk-analytics/
├── analyse_portefeuille.py   Analyse complète (≈ 360 lignes commentées)
├── telecharger_donnees.py    Mise à jour des prix (optionnel)
├── data/                     Prix de clôture des 15 actifs et des 2 indices
├── resultats/                Graphiques et rapport générés
└── web/index.html            Tableau de bord
```

---

## Limites

- **Période courte** (16 mois) : les rendements estimés, et donc les poids optimaux, sont sensibles à la période choisie.
- **VaR paramétrique** : elle suppose des rendements normaux et sous-estime les pertes extrêmes. Une VaR historique ou une Expected Shortfall seraient plus prudentes.
- **Optimisation sur les données passées** : le Sharpe optimisé est mesuré sur la période qui a servi à l'optimisation. Un test hors échantillon serait l'étape suivante.

---

## Équipe et contribution

Projet réalisé en équipe de 4.

**Ma contribution (Jessy KOUOLA)** :
- le **code Python** d'analyse (une partie écrite avec l'aide d'outils d'IA) ;
- la **frontière efficiente** et l'optimisation de Markowitz ;
- l'**optimisation du tableau de bord web**.

`Python` `pandas` `NumPy` `SciPy` `Matplotlib` `Markowitz` `VaR` `CAPM` `Gestion de portefeuille`

📫 [LinkedIn](https://www.linkedin.com/in/jessykouola)
