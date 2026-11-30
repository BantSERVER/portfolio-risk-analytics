"""
Analyse de risque et construction de deux portefeuilles : Serenity et Velocity.

Étapes :
  1. Charger les prix (dossier data/)
  2. Calculer les rendements, la volatilité, la VaR et le bêta de chaque actif
  3. Classer les actifs du moins risqué au plus risqué
  4. Construire deux portefeuilles : Serenity (prudent) et Velocity (dynamique)
  5. Mesurer chaque portefeuille : rendement, volatilité, Sharpe, drawdown, VaR, CAPM
  6. Optimiser les poids (frontière efficiente de Markowitz)
  7. Enregistrer les graphiques, le rapport et le tableau de bord web

Lancer :  python analyse_portefeuille.py
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # génère les images sans ouvrir de fenêtre
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import norm


# =============================================================================
# PARAMÈTRES (à modifier ici)
# =============================================================================

ACTIONS = ["MSFT", "GOOGL", "AMZN", "META", "NVDA", "TSLA", "JPM", "XOM", "JNJ", "PG"]
OBLIGATIONS = ["IEF", "BND", "LQD", "HYG", "TLT"]   # ETF obligataires
INDICE_MARCHE = "SP500"     # référence pour le CAPM
INDICE_BETA = "NASDAQ"      # référence pour le bêta des actions

MONTANT_INVESTI = 2_000_000_000   # 2 milliards de dollars
TAUX_SANS_RISQUE = 0.03           # 3 % par an
NB_ACTIFS_PAR_PORTEFEUILLE = 7
JOURS_PAR_AN = 252
POIDS_MAX = 0.35                  # un actif ne dépasse pas 35 % du portefeuille optimisé
GRAINE_ALEATOIRE = 42             # rend les résultats identiques à chaque lancement

DOSSIER_DATA = Path("data")
DOSSIER_RESULTATS = Path("resultats")
DOSSIER_WEB = Path("web")


# =============================================================================
# 1. CHARGEMENT DES DONNÉES
# =============================================================================

def charger_prix(tickers):
    """Lit un fichier CSV (Date, Close) par ticker et les assemble en un tableau."""
    colonnes = {}
    for ticker in tickers:
        fichier = DOSSIER_DATA / f"{ticker}.csv"
        df = pd.read_csv(fichier, parse_dates=["Date"], index_col="Date")
        colonnes[ticker] = df["Close"]
    prix = pd.DataFrame(colonnes)
    return prix.dropna()   # on garde uniquement les dates communes à tous


# =============================================================================
# 2. MÉTRIQUES PAR ACTIF
# =============================================================================

def var_parametrique(rendements, horizon=10, confiance=0.99, montant=MONTANT_INVESTI):
    """VaR normale : perte maximale attendue sur 'horizon' jours, dans 99 % des cas."""
    moyenne = rendements.mean() * horizon
    ecart_type = rendements.std() * np.sqrt(horizon)
    z = norm.ppf(confiance)                      # 2,33 pour 99 %
    return max(0.0, (z * ecart_type - moyenne) * montant)


def beta(rendements_actif, rendements_marche):
    """Bêta = covariance(actif, marché) / variance(marché)."""
    return rendements_actif.cov(rendements_marche) / rendements_marche.var()


def max_drawdown(rendements):
    """Pire baisse entre un plus haut et un plus bas (en %)."""
    valeur = np.exp(rendements.cumsum())         # évolution d'1 $ investi
    plus_haut = valeur.cummax()
    return ((valeur - plus_haut) / plus_haut).min()


# =============================================================================
# 3. MESURES D'UN PORTEFEUILLE
# =============================================================================

def mesures_portefeuille(poids, rendements):
    """Rendement et volatilité annuels d'un portefeuille pour des poids donnés."""
    rendement = np.sum(rendements.mean() * poids) * JOURS_PAR_AN
    volatilite = np.sqrt(poids @ (rendements.cov() * JOURS_PAR_AN) @ poids)
    return rendement, volatilite


def sharpe(poids, rendements):
    rendement, volatilite = mesures_portefeuille(poids, rendements)
    return (rendement - TAUX_SANS_RISQUE) / volatilite


# =============================================================================
# 4. OPTIMISATION (MARKOWITZ)
# =============================================================================

def optimiser_sharpe(rendements):
    """Cherche les poids qui maximisent le ratio de Sharpe.
    Contraintes : pas de vente à découvert, et aucun actif au-dessus de POIDS_MAX
    (sans ce plafond, l'optimiseur met tout sur un ou deux actifs)."""
    n = rendements.shape[1]
    poids_depart = np.repeat(1 / n, n)
    contraintes = {"type": "eq", "fun": lambda w: np.sum(w) - 1}   # somme des poids = 100 %
    bornes = [(0, POIDS_MAX)] * n                                  # chaque poids entre 0 et 35 %
    resultat = minimize(lambda w: -sharpe(w, rendements), poids_depart,
                        bounds=bornes, constraints=contraintes)
    return resultat.x


def frontiere_efficiente(rendements, nb_points=80):
    """Pour chaque rendement cible, cherche la volatilité minimale (mêmes contraintes)."""
    n = rendements.shape[1]
    poids_depart = np.repeat(1 / n, n)
    bornes = [(0, POIDS_MAX)] * n
    rendements_annuels = rendements.mean() * JOURS_PAR_AN
    cibles = np.linspace(rendements_annuels.min(), rendements_annuels.max(), nb_points)

    points = []
    for cible in cibles:
        contraintes = [
            {"type": "eq", "fun": lambda w: np.sum(w) - 1},
            {"type": "eq", "fun": lambda w, c=cible: mesures_portefeuille(w, rendements)[0] - c},
        ]
        resultat = minimize(lambda w: mesures_portefeuille(w, rendements)[1], poids_depart,
                            bounds=bornes, constraints=contraintes)
        if resultat.success:   # certaines cibles sont impossibles avec le plafond : on les ignore
            points.append((resultat.fun, cible))
    return pd.DataFrame(points, columns=["volatilite", "rendement"])


# =============================================================================
# 5. GRAPHIQUES
# =============================================================================

def enregistrer(fig, nom):
    fig.tight_layout()
    fig.savefig(DOSSIER_RESULTATS / nom, dpi=120)
    plt.close(fig)


def graphique_base100(prix, nom):
    fig, ax = plt.subplots(figsize=(10, 5))
    (prix / prix.iloc[0] * 100).plot(ax=ax)
    ax.set_title(f"{nom} : évolution des prix (base 100)")
    ax.set_ylabel("Base 100")
    ax.legend(ncol=4, fontsize=8)
    enregistrer(fig, f"{nom}_base100.png")


def graphique_var_glissante(rendements_portefeuille, nom):
    """VaR 10 jours 99 % recalculée chaque jour sur les 60 derniers jours."""
    fenetre = 60
    var = [var_parametrique(rendements_portefeuille.iloc[i - fenetre:i])
           for i in range(fenetre, len(rendements_portefeuille))]
    serie = pd.Series(var, index=rendements_portefeuille.index[fenetre:]) / 1e6
    fig, ax = plt.subplots(figsize=(10, 5))
    serie.plot(ax=ax)
    ax.set_title(f"{nom} : VaR 10 jours à 99 % (fenêtre glissante de {fenetre} jours)")
    ax.set_ylabel("Millions de $")
    enregistrer(fig, f"{nom}_var_glissante.png")


def graphique_frontiere(rendements, poids_optimaux, nom):
    # Nuage de portefeuilles aléatoires (pour situer la frontière)
    rng = np.random.default_rng(GRAINE_ALEATOIRE)
    nuage = []
    while len(nuage) < 3000:
        w = rng.random(rendements.shape[1])
        w = w / w.sum()
        if w.max() <= POIDS_MAX:            # mêmes règles que l'optimisation
            nuage.append(mesures_portefeuille(w, rendements))
    nuage = pd.DataFrame(nuage, columns=["rendement", "volatilite"])

    frontiere = frontiere_efficiente(rendements)
    r_opt, v_opt = mesures_portefeuille(poids_optimaux, rendements)
    poids_egaux = np.repeat(1 / rendements.shape[1], rendements.shape[1])
    r_eq, v_eq = mesures_portefeuille(poids_egaux, rendements)

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(nuage["volatilite"], nuage["rendement"], s=4, alpha=0.3, label="Portefeuilles aléatoires")
    ax.plot(frontiere["volatilite"], frontiere["rendement"], color="black", lw=2, label="Frontière efficiente")
    ax.scatter(v_opt, r_opt, marker="*", s=300, color="gold", edgecolor="black", zorder=3, label="Sharpe maximal")
    ax.scatter(v_eq, r_eq, marker="o", s=80, color="red", edgecolor="black", zorder=3, label="Poids égaux")
    ax.set_xlabel("Volatilité annuelle")
    ax.set_ylabel("Rendement annuel")
    ax.set_title(f"{nom} : frontière efficiente de Markowitz")
    ax.legend()
    enregistrer(fig, f"{nom}_frontiere.png")


# =============================================================================
# PROGRAMME PRINCIPAL
# =============================================================================

def main():
    DOSSIER_RESULTATS.mkdir(exist_ok=True)
    DOSSIER_WEB.mkdir(exist_ok=True)

    # --- 1. Données ---
    prix = charger_prix(ACTIONS + OBLIGATIONS + [INDICE_MARCHE, INDICE_BETA])
    rendements = np.log(prix / prix.shift(1)).dropna()          # rendements logarithmiques
    marche = rendements.pop(INDICE_MARCHE)
    nasdaq = rendements.pop(INDICE_BETA)
    prix = prix.drop(columns=[INDICE_MARCHE, INDICE_BETA])
    periode = f"{prix.index[0]:%d/%m/%Y} au {prix.index[-1]:%d/%m/%Y}"
    print(f"Données : {len(prix.columns)} actifs, {len(rendements)} jours ({periode})")

    # --- 2. Métriques par actif ---
    actifs = pd.DataFrame(index=rendements.columns)
    actifs["Volatilité annuelle"] = rendements.std() * np.sqrt(JOURS_PAR_AN)
    actifs["VaR 10j 99% (M$)"] = [var_parametrique(rendements[t]) / 1e6 for t in actifs.index]
    actifs["Bêta Nasdaq"] = [beta(rendements[t], nasdaq) if t in ACTIONS else np.nan for t in actifs.index]

    # --- 3. Score de risque (rang : 1 = le moins risqué) ---
    rang_volatilite = actifs["Volatilité annuelle"].rank()
    rang_beta = actifs["Bêta Nasdaq"].abs().rank()
    # Actions : 70 % volatilité + 30 % bêta | Obligations : volatilité seule
    actifs["Score de risque"] = np.where(actifs.index.isin(ACTIONS),
                                         0.7 * rang_volatilite + 0.3 * rang_beta,
                                         rang_volatilite)
    actifs = actifs.sort_values("Score de risque")
    actifs.round(4).to_csv(DOSSIER_RESULTATS / "metriques_par_actif.csv")

    # --- 4. Les deux portefeuilles ---
    portefeuilles = {
        "Serenity": list(actifs.index[:NB_ACTIFS_PAR_PORTEFEUILLE]),    # les moins risqués
        "Velocity": list(actifs.index[-NB_ACTIFS_PAR_PORTEFEUILLE:]),   # les plus risqués
    }

    # --- 5 et 6. Mesures, optimisation et graphiques ---
    resume = []
    for nom, tickers in portefeuilles.items():
        r = rendements[tickers]
        poids_egaux = np.repeat(1 / len(tickers), len(tickers))
        r_portefeuille = r @ poids_egaux                               # rendement quotidien

        rendement, volatilite = mesures_portefeuille(poids_egaux, r)
        beta_capm = beta(r_portefeuille, marche)
        alpha_capm = (r_portefeuille.mean() - beta_capm * marche.mean()) * JOURS_PAR_AN

        poids_optimaux = optimiser_sharpe(r)
        r_opt, v_opt = mesures_portefeuille(poids_optimaux, r)

        resume.append({
            "Portefeuille": nom,
            "Actifs": ", ".join(tickers),
            "Rendement annuel": rendement,
            "Volatilité annuelle": volatilite,
            "Sharpe": sharpe(poids_egaux, r),
            "Max drawdown": max_drawdown(r_portefeuille),
            "VaR 10j 99% (M$)": var_parametrique(r_portefeuille) / 1e6,
            "Bêta CAPM (S&P 500)": beta_capm,
            "Alpha CAPM annuel": alpha_capm,
            "Sharpe optimisé": sharpe(poids_optimaux, r),
            "Rendement optimisé": r_opt,
            "Volatilité optimisée": v_opt,
            "Poids optimaux": {t: round(p, 3) for t, p in zip(tickers, poids_optimaux) if p > 0.005},
        })

        graphique_base100(prix[tickers], nom)
        graphique_var_glissante(r_portefeuille, nom)
        graphique_frontiere(r, poids_optimaux, nom)

    ecrire_rapport(actifs, resume, periode)
    ecrire_site(resume, periode)
    print(f"Terminé. Résultats dans '{DOSSIER_RESULTATS}/', tableau de bord dans '{DOSSIER_WEB}/index.html'.")


# =============================================================================
# 7. RAPPORT ET SITE WEB
# =============================================================================

def pct(x):
    return f"{x:.1%}"


def ecrire_rapport(actifs, resume, periode):
    """Rapport Markdown, réécrit à chaque lancement (pas d'accumulation)."""
    lignes = [f"# Rapport d'analyse : période du {periode}", "",
              f"Montant investi : {MONTANT_INVESTI / 1e9:.0f} Md$ · taux sans risque : {pct(TAUX_SANS_RISQUE)}", ""]
    for p in resume:
        lignes += [
            f"## {p['Portefeuille']}",
            f"Actifs : {p['Actifs']}", "",
            "| Indicateur | Poids égaux | Poids optimisés |",
            "|---|---|---|",
            f"| Rendement annuel | {pct(p['Rendement annuel'])} | {pct(p['Rendement optimisé'])} |",
            f"| Volatilité annuelle | {pct(p['Volatilité annuelle'])} | {pct(p['Volatilité optimisée'])} |",
            f"| Ratio de Sharpe | {p['Sharpe']:.2f} | {p['Sharpe optimisé']:.2f} |",
            f"| Max drawdown | {pct(p['Max drawdown'])} | |",
            f"| VaR 10 jours 99 % | {p['VaR 10j 99% (M$)']:.0f} M$ | |",
            f"| Bêta CAPM (S&P 500) | {p['Bêta CAPM (S&P 500)']:.2f} | |",
            f"| Alpha CAPM annuel | {pct(p['Alpha CAPM annuel'])} | |",
            "",
            "Poids optimaux : " + ", ".join(f"{t} {w:.0%}" for t, w in p["Poids optimaux"].items()),
            "",
        ]
    lignes += ["## Métriques par actif (classées du moins au plus risqué)", "",
               actifs.round(3).to_markdown()]
    (DOSSIER_RESULTATS / "rapport.md").write_text("\n".join(lignes), encoding="utf-8")


def ecrire_site(resume, periode):
    """Petit tableau de bord HTML statique (s'ouvre directement dans le navigateur)."""
    cartes = ""
    for p in resume:
        nom = p["Portefeuille"]
        cartes += f"""
    <section class="carte">
      <h2>{nom}</h2>
      <p class="actifs">{p['Actifs']}</p>
      <div class="kpis">
        <div><span>{pct(p['Rendement annuel'])}</span>Rendement</div>
        <div><span>{pct(p['Volatilité annuelle'])}</span>Volatilité</div>
        <div><span>{p['Sharpe']:.2f}</span>Sharpe</div>
        <div><span>{p['VaR 10j 99% (M$)']:.0f} M$</span>VaR 10j 99 %</div>
        <div><span>{pct(p['Max drawdown'])}</span>Max drawdown</div>
        <div><span>{p['Bêta CAPM (S&P 500)']:.2f}</span>Bêta</div>
      </div>
      <img src="../resultats/{nom}_frontiere.png" alt="Frontière efficiente {nom}">
      <img src="../resultats/{nom}_base100.png" alt="Base 100 {nom}">
      <img src="../resultats/{nom}_var_glissante.png" alt="VaR glissante {nom}">
    </section>"""

    html = f"""<!DOCTYPE html>
<html lang="fr">
<head>
<meta charset="utf-8">
<title>Serenity & Velocity : analyse de risque</title>
<style>
  body {{ font-family: system-ui, sans-serif; margin: 0; padding: 24px; background: #0b1220; color: #e8eefc; }}
  h1 {{ margin: 0 0 4px; }} .sous-titre {{ color: #8fa3c7; margin: 0 0 24px; }}
  .grille {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(460px, 1fr)); gap: 24px; }}
  .carte {{ background: #121a2b; border: 1px solid #1f2a44; border-radius: 14px; padding: 20px; }}
  .actifs {{ color: #8fa3c7; font-size: 14px; }}
  .kpis {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 12px; margin: 16px 0; }}
  .kpis div {{ background: #0b1220; border-radius: 10px; padding: 10px; font-size: 13px; color: #8fa3c7; }}
  .kpis span {{ display: block; font-size: 22px; font-weight: 700; color: #e8eefc; }}
  img {{ width: 100%; border-radius: 8px; margin-top: 12px; background: #fff; }}
</style>
</head>
<body>
  <h1>Serenity & Velocity</h1>
  <p class="sous-titre">Analyse de risque de deux portefeuilles · {MONTANT_INVESTI / 1e9:.0f} Md$ · données du {periode}</p>
  <div class="grille">{cartes}
  </div>
</body>
</html>
"""
    (DOSSIER_WEB / "index.html").write_text(html, encoding="utf-8")


if __name__ == "__main__":
    main()
