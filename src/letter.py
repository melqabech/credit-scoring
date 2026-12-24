"""Réponse au client signalé : motifs, plan chiffré, limites et droit de faire réexaminer la décision.

Usage : python -m src.letter --id 898
Modèle de texte de démonstration, à faire valider par la conformité avant tout usage réel.
"""
import argparse

import joblib
import numpy as np
import pandas as pd

from . import config as C
from . import data_processing as dp
from . import features as fe
from . import recourse as R


def money(x):
    return f"{x:,.0f}".replace(",", " ") + " NT$"


def pct(x, digits=0):
    return f"{100 * x:.{digits}f} %".replace(".", ",")


def spend_text(share):
    return {1.0: "vos achats habituels restent possibles", 0.5: "vos achats sont réduits de moitié",
            0.0: "vous suspendez vos achats par carte"}[float(share)]


class RecourseAdvisor:
    """Charge le modèle v3 et prépare la réponse d'un client."""

    def __init__(self, path=C.MODELS_DIR / "recourse_v3.joblib"):
        self.a = joblib.load(path)

    def predict(self, X):
        a = self.a
        return a["calibrator"].predict(a["model"].predict_proba(X[a["features"]])[:, 1])

    def study(self, raw_row):
        """Dossier brut d'un client (1 ligne) -> dictionnaire : décision, motifs, chemin, plans, table."""
        a, X = self.a, fe.build_features(raw_row)
        p = float(self.predict(X)[0])
        out = {"pd": p, "seuil": a["threshold"], "signale": p >= a["threshold"]}
        if not out["signale"]:
            return out
        c = R.reasons(a["model"], X[a["features"]]).iloc[0].sort_values(ascending=False)
        out["motifs"] = c[c > 0].head(3)
        t = R.explore(raw_row, self.predict)
        target = a["threshold"] - a["margin"]
        fast, soft = R.best_plans(t, target)
        out.update(table=t, cible=target, chemin=R.classify(t, target).iloc[0],
                   capacite=float(R.capacity(raw_row)[0]), solde=float(max(raw_row["BILL_AMT1"].iloc[0], 0)),
                   rapide=fast.iloc[0] if len(fast) else None, douce=soft.iloc[0] if len(soft) else None)
        if out["chemin"] == "à étaler":
            e = t[(t["pd_sure"] < target) & t["a_etaler"]].sort_values(["mois", "achats", "paiement_moyen"],
                                                                       ascending=[True, False, True])
            out["etale"] = e.iloc[0]
        return out


def plan_text(name, r, threshold):
    n = int(r["mois"])
    if n == 1:
        pay = f"le mois prochain, payer {money(r['paiement_1'])} à l'heure"
    elif r["paiement_suite"] == r["paiement_1"]:
        pay = f"pendant {n} mois, payer {money(r['paiement_1'])} par mois, à l'heure"
    else:
        pay = (f"pendant {n} mois, payer à l'heure : {money(r['paiement_1'])} le premier mois, "
               f"puis au plus {money(r['paiement_suite'])} par mois")
    return (f"- {name} : {pay} ; {spend_text(r['achats'])}. "
            f"Risque estimé ensuite : {pct(r['pd'])} (seuil : {pct(threshold, 1)}).")


def write(client_id, s):
    if not s["signale"]:
        return f"Client {client_id} : PD {pct(s['pd'], 1)}, sous le seuil de {pct(s['seuil'], 1)}. Aucune réponse à envoyer."
    lines = [f"Client {client_id}", "",
             "Votre demande n'a pas pu être acceptée automatiquement. Voici pourquoi, et ce que vous pouvez faire.", "",
             "Ce qui a le plus pesé :"]
    lines += [f"{i}. {m}" for i, m in enumerate(s["motifs"].index, 1)]
    lines += ["", "Ce que vous pouvez faire :"]
    if s["chemin"] == "accessible":
        lines.append(plan_text("Option rapide", s["rapide"], s["seuil"]))
        if not np.array_equal(s["rapide"][["mois", "part_payee", "achats"]], s["douce"][["mois", "part_payee", "achats"]]):
            lines.append(plan_text("Option douce", s["douce"], s["seuil"]))
    elif s["chemin"] == "à étaler":
        lines.append(plan_text("Plan possible", s["etale"], s["seuil"]))
        lines.append("  Le premier versement dépasse ce que vous avez versé ces six derniers mois : "
                     "contactez-nous pour étudier son étalement.")
    elif s["chemin"] == "trop cher":
        lines.append("- Les plans qui suffiraient demandent plus que vos versements habituels. "
                     "Un conseiller doit étudier une solution avec vous.")
    else:
        lines.append("- Nous n'avons pas trouvé de plan de six mois qui suffise à lui seul. Votre dossier doit être "
                     "revu par un conseiller : le blocage ne dépend pas seulement de vos prochains paiements.")
    lines += ["", "Vos droits : vous pouvez présenter vos observations et demander qu'une personne réexamine la décision.",
              "Ce plan est une estimation, pas une promesse d'accord : votre situation sera réévaluée à la nouvelle demande."]
    return "\n".join(lines)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--id", type=int, default=898)
    i = ap.parse_args().id
    print(write(i, RecourseAdvisor().study(dp.clean(dp.load_raw()).drop(columns=[C.TARGET]).loc[[i]])))
