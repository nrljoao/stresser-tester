import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf

PASTA = Path(__file__).parent
NOMES = ["SPYL", "VHYL", "O", "BTC"]
TICKERS = ["CSPX.AS", "VHYL.AS", "O", "BTC-USD", "EURUSD=X"]
TITULOS = ["Risco e correlações", "Backtest histórico", "Markowitz e drawdown", "Monte Carlo",
           "Signal Stacking e plano do mês", "Passado vs. futuro", "Stress test"]

st.set_page_config(page_title="Stress Tester de Portfólios", page_icon="📉")


@st.cache_data(ttl=6 * 3600, show_spinner=False)
def baixar(ticker):
    for _ in range(3):
        try:
            df = yf.Ticker(ticker).history(period="10y", auto_adjust=True)
            if not df.empty:
                s = df["Close"].copy()
                s.index = pd.to_datetime(s.index).tz_localize(None).normalize()
                return s[~s.index.duplicated(keep="last")]
        except Exception:
            pass
        time.sleep(2)
    raise ValueError(f"O Yahoo não devolveu dados para {ticker}. Tenta mais tarde ou carrega um CSV.")


def ler_csv(ficheiro):
    df = pd.read_csv(ficheiro, index_col=0, parse_dates=True).sort_index()
    falta = [t for t in TICKERS if t not in df.columns]
    if falta:
        raise ValueError(f"Faltam colunas no CSV: {', '.join(falta)}")
    return {t: df[t].dropna() for t in TICKERS}


def correr(params, series, caixa):
    celulas = (PASTA / "motor.py").read_text(encoding="utf-8").split("\n\n#%% CELULA\n")
    blocos = []  # resultados, para continuarem visíveis depois de cliques
    linhas = []

    def escrever(*args, **kwargs):
        linhas.append(" ".join(str(a) for a in args))

    def despejar():
        if linhas:
            blocos.append(("texto", "\n".join(linhas)))
            linhas.clear()

    def mostrar():
        despejar()
        fig = plt.gcf()
        fig.savefig(PASTA / "_tmp.png", dpi=130, bbox_inches="tight")
        blocos.append(("imagem", (PASTA / "_tmp.png").read_bytes()))
        plt.close(fig)

    ns = {"PARAMS": params, "SERIES": series, "print": escrever, "input": lambda *_: str(caixa)}
    original = plt.show
    plt.show = mostrar
    barra = st.progress(0.0, "A calcular...")
    try:
        for i, codigo in enumerate(celulas):
            if 1 <= i <= len(TITULOS):
                blocos.append(("titulo", TITULOS[i - 1]))
            exec(codigo, ns)
            despejar()
            barra.progress((i + 1) / len(celulas), "A calcular...")
    finally:
        plt.show = original
        plt.close("all")
        barra.empty()
    return blocos, ns["nome_pdf"], Path(ns["nome_pdf"]).read_bytes()


st.title("Stress Tester de Portfólios")
st.caption("Simulação educativa com dados históricos. Não é aconselhamento financeiro. Sem impostos.")

with st.form("dados"):
    st.subheader("Carteira")
    pesos, saldos = [], {}
    for nome, peso in zip(NOMES, [60, 20, 10, 10]):
        a, b = st.columns(2)
        pesos.append(a.number_input(f"{nome}: peso alvo (%)", 0, 100, peso))
        saldos[nome] = b.number_input(f"{nome}: saldo atual (EUR)", 0.0, value=0.0)
    caixa = st.number_input("Caixa na corretora (EUR)", 0.0, value=0.0)
    aporte = st.number_input("Aporte mensal (EUR)", 10.0, value=100.0)
    anos = st.slider("Anos de projeção (Monte Carlo)", 5, 30, 20)
    comissao = st.number_input("Comissão por operação (%)", 0.0, 2.0, 0.1, step=0.05)
    csv = st.file_uploader("Preços em CSV (só se o Yahoo falhar)", type="csv")
    ok = st.form_submit_button("Testar carteira", type="primary", width="stretch")

if ok:
    st.session_state.pop("res", None)
    if sum(pesos) != 100:
        st.error(f"Os pesos somam {sum(pesos)}%. Têm de somar 100%.")
    elif sum(saldos.values()) + caixa <= 0:
        st.error("Preenche pelo menos um saldo ou a caixa.")
    else:
        params = {"PESOS": np.array(pesos) / 100, "SALDO_ATUAL_EUR": saldos, "APORTE_MENSAL": aporte,
                  "ANOS_PROJECAO": anos, "COMISSAO": comissao / 100}
        try:
            with st.spinner("A obter preços..."):
                series = ler_csv(csv) if csv else {t: baixar(t) for t in TICKERS}
            st.session_state.res = correr(params, series, caixa)
            st.session_state.precos = pd.DataFrame(series).to_csv()
        except Exception as e:
            st.error(f"Erro: {e}")

if "res" in st.session_state:
    blocos, nome_pdf, pdf = st.session_state.res
    st.download_button("Descarregar relatório PDF", pdf, nome_pdf, "application/pdf",
                       on_click="ignore", width="stretch")
    for tipo, conteudo in blocos:
        if tipo == "titulo":
            st.subheader(conteudo)
        elif tipo == "texto":
            st.code(conteudo, language=None, wrap_lines=True)
        else:
            st.image(conteudo, width="stretch")
    st.download_button("Guardar preços em CSV (cópia de segurança)", st.session_state.precos,
                       "precos.csv", "text/csv", on_click="ignore")
