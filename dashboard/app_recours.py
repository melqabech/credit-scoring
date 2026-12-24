"""Page de démonstration du recours client.  Lancer : streamlit run dashboard/app_recours.py"""
import sys
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import config as C
from src import data_processing as dp
from src import letter as L
from src import recourse as R

st.set_page_config(page_title="Refus expliqué et réparable", layout="wide")


@st.cache_resource
def load():
    return L.RecourseAdvisor(), dp.clean(dp.load_raw()).drop(columns=[C.TARGET])


advisor, raw = load()
st.title("Refus expliqué et réparable")
st.caption("Données UCI (Taïwan, 2005), montants en NT$. Démonstration : les plans sont des estimations, pas des promesses.")

i = st.sidebar.number_input("Numéro du client (1 à 30 000)", 1, len(raw), 898)
row = raw.loc[[int(i)]]
s = advisor.study(row)
a, b, c = st.columns(3)
a.metric("Risque de défaut estimé", L.pct(s["pd"], 1))
b.metric("Seuil de décision", L.pct(s["seuil"], 1))
c.metric("Décision", "à revoir" if s["signale"] else "acceptée", border=False)

if s["signale"]:
    left, right = st.columns(2)
    with left:
        st.subheader("Réponse au client")
        st.text(L.write(int(i), s))
    with right:
        st.subheader("Et si le client suivait ce plan ?")
        share = st.select_slider("Versement mensuel, en part du solde actuel", C.RECOURSE_PAY_GRID, 0.1,
                                 format_func=lambda x: "minimum" if x == 0 else L.pct(x, 1))
        spend = st.radio("Achats", C.RECOURSE_SPEND_GRID, horizontal=True,
                         format_func=lambda x: {1.0: "habituels", 0.5: "réduits de moitié", 0.0: "suspendus"}[x])
        t = s["table"]
        p = t[(t["part_payee"] == share) & (t["achats"] == spend)][["mois", "pd"]]
        p = pd.concat([pd.DataFrame({"mois": [0], "pd": [s["pd"]]}), p])
        line = alt.Chart(p).mark_line(point=True, color=C.COLORS["blue"]).encode(
            x=alt.X("mois:O", title="mois de plan suivis", axis=alt.Axis(labelAngle=0)),
            y=alt.Y("pd:Q", title="risque de défaut estimé", axis=alt.Axis(format=".0%"), scale=alt.Scale(domainMin=0)),
            tooltip=[alt.Tooltip("mois:O"), alt.Tooltip("pd:Q", format=".1%")])
        rule = alt.Chart(pd.DataFrame({"y": [s["seuil"]]})).mark_rule(strokeDash=[4, 4], color="#666666").encode(y="y:Q")
        st.altair_chart(line + rule, width="stretch")
        _, paid = R.simulate(row, share, spend)
        st.dataframe(pd.DataFrame([[L.money(x) for x in paid[0]]], columns=[f"mois {k}" for k in range(1, 7)]), hide_index=True)
        st.caption(f"Ligne pointillée : seuil. Plus gros versement des 6 derniers mois : {L.money(s['capacite'])}.")
else:
    st.success("Le client est sous le seuil : aucune réponse à envoyer.")
