"""Auditoria de risco de portfólio. Tudo em EUR, dados semanais."""
import io
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf
from fpdf import FPDF
from scipy.optimize import minimize
from scipy.stats import chi2

N = ["SPYL", "VHYL", "O", "BTC"]
REAL = {"SPYL": ("CSPX.AS", "EUR"), "VHYL": ("VHYL.AS", "EUR"), "O": ("O", "USD"), "BTC": ("BTC-USD", "USD")}
PROXY = {"SPYL": "SPY", "VHYL": "VYM"}  # substitutos em USD, só para antes de o ETF real existir
# Retorno anual composto NOMINAL em EUR: são PRESSUPOSTOS, não previsões
CENARIOS = {"Mau": [0.03, 0.03, 0.02, -0.10], "Base": [0.065, 0.06, 0.06, 0.08], "Bom": [0.09, 0.08, 0.08, 0.25]}
INFLACAO, TAXA_CAIXA, S = 0.025, 0.02, 52


@st.cache_data(ttl=6 * 3600, show_spinner=False)
def baixar(ticker):
    for _ in range(3):
        try:
            df = yf.Ticker(ticker).history(period="max", auto_adjust=True)
            if not df.empty:
                s = df["Close"].copy()
                s.index = pd.to_datetime(s.index).tz_localize(None).normalize()
                return s[~s.index.duplicated(keep="last")]
        except Exception:
            pass
        time.sleep(2)
    raise ValueError(f"O Yahoo não devolveu dados para {ticker}. Tenta daqui a uns minutos.")


def semanal(precos, fx=None):
    s = precos if fx is None else (precos / fx.reindex(precos.index, method="ffill")).dropna()
    s = s.resample("W-FRI").last().ffill()
    s = s[s.index <= pd.Timestamp.today().normalize()]  # ignora a semana incompleta
    return s.pct_change().dropna()


def construir(dados):
    """Retornos semanais em EUR: ativo real quando existe, substituto antes disso."""
    fx, cols, notas = dados["EURUSD=X"], {}, []
    for n, (t, moeda) in REAL.items():
        r = semanal(dados[t], fx if moeda == "USD" else None)
        if n in PROXY:
            p = semanal(dados[PROXY[n]], fx)
            junto = pd.concat([r, p], axis=1).dropna()
            notas.append(f"{n}: antes de {r.index[0]:%Y-%m} usa {PROXY[n]} (correlação semanal {junto.corr().iloc[0, 1]:.2f})")
            r = r.combine_first(p)
        cols[n] = r
    R = pd.DataFrame(cols)
    R = R[R[["SPYL", "VHYL", "O"]].notna().all(axis=1)]
    return R, notas


def filtro(r, a, b, v):
    h = np.empty(len(r) + 1)
    h[0] = v
    w = v * (1 - a - b)
    for t in range(len(r)):
        h[t + 1] = w + a * r[t] ** 2 + b * h[t]
    return h


def garch(r):
    """GARCH(1,1) com variância de longo prazo fixa: a volatilidade muda no tempo."""
    r = r - r.mean()
    v = r.var()

    def nll(p):
        if p.sum() > 0.98:
            return 1e10
        h = filtro(r, p[0], p[1], v)[:-1]
        return np.sum(np.log(h) + r ** 2 / h)

    a, b = minimize(nll, [0.1, 0.8], bounds=[(0.01, 0.4), (0.4, 0.97)], method="L-BFGS-B").x
    if a + b > 0.98:
        b = 0.98 - a
    return a, b, v


def simular(R, pesos, inicial, aporte_mes, anos, g, n=4000, seed=42):
    """Filtered Historical Simulation. Aportes vão para o ativo abaixo do alvo (sem vendas)."""
    J = R.dropna().values
    par = [garch(J[:, i]) for i in range(4)]
    hs = np.column_stack([filtro(J[:, i] - J[:, i].mean(), *par[i]) for i in range(4)])
    z = (J - J.mean(0)) / np.sqrt(hs[:-1])
    z = (z - z.mean(0)) / z.std(0)
    a, b, v = (np.array(x) for x in zip(*par))
    mu = np.log1p(np.array(g)) / S
    rng = np.random.default_rng(seed)
    h = np.tile(hs[-1], (n, 1))
    val = np.tile(inicial, (n, 1)).astype(float)
    custo = val.sum(1)
    cota, pico, mdd = np.ones(n), np.ones(n), np.zeros(n)
    aporte = aporte_mes * 12 / S
    semanas = anos * S
    idx = rng.integers(0, len(z), n)
    medianas = []
    for t in range(semanas):
        novo = rng.random(n) < 0.25  # blocos de ~4 semanas
        idx = np.where(novo, rng.integers(0, len(z), n), (idx + 1) % len(z))
        e = np.sqrt(h) * z[idx]
        h = v * (1 - a - b) + a * e ** 2 + b * h
        antes = val.sum(1)
        val = val * np.exp(mu + e)
        depois = val.sum(1)
        cota *= np.divide(depois, antes, out=np.ones(n), where=antes > 0)
        pico = np.maximum(pico, cota)
        mdd = np.minimum(mdd, cota / pico - 1)
        falta = np.maximum((depois + aporte)[:, None] * pesos - val, 0)
        val += aporte * falta / falta.sum(1, keepdims=True)
        custo += aporte
        if (t + 1) % S == 0:
            medianas.append(np.percentile(val.sum(1) / (1 + INFLACAO) ** ((t + 1) / S), [5, 50, 95]))
    return val.sum(1), mdd, custo, np.array(medianas)


def cenarios_stress(R, saldos, caixa):
    total = saldos.sum() + caixa
    out = []
    for nome, ini, fim, btc in [("Crise 2008", "2007-10-01", "2009-03-13", -0.50), ("Covid 2020", "2020-02-14", "2020-03-27", None),
                                ("Inflação 2022", "2022-01-01", "2022-10-14", None)]:
        j = R.loc[ini:fim]
        if len(j) < 4:
            continue
        cam = (1 + j.fillna(0)).cumprod()
        if btc is not None and j["BTC"].isna().any():
            cam["BTC"] = np.linspace(1, 1 + btc, len(j))
        v = np.concatenate([[total], cam.values @ saldos + caixa])
        out.append((nome + (" (BTC assumido -50%)" if btc is not None and j["BTC"].isna().any() else ""), (v / np.maximum.accumulate(v) - 1).min()))
    for nome, ch in [("Crash de ações", [-.40, -.38, -.40, -.60]), ("Colapso cripto", [-.05, -.03, 0, -.80]),
                     ("Juros disparam", [-.20, -.15, -.35, -.40]), ("Euro sobe 20% vs dólar", [-.17, -.14, -.17, -.17])]:
        out.append((nome, float(saldos @ ch) / total))
    return out


def var_fora_amostra(port, janela=260):
    """VaR 95% semanal, só com informação do passado (parâmetros revistos 1x por ano)."""
    r = port.values
    previsto = np.full(len(r), np.nan)
    for ini in range(janela, len(r), S):
        passado = r[:ini]
        m = passado.mean()
        a, b, v = garch(passado)
        fim = min(ini + S, len(r))
        h = filtro(r[:fim] - m, a, b, v)[:-1]
        q = np.quantile((passado - m) / np.sqrt(h[:ini]), 0.05)
        previsto[ini:fim] = m + q * np.sqrt(h[ini:fim])
    ok = ~np.isnan(previsto)
    f = (r[ok] < previsto[ok]).astype(int)

    def ll(k, n, p):
        return (n - k) * np.log(max(1 - p, 1e-12)) + k * np.log(max(p, 1e-12))

    n, x = len(f), f.sum()
    p_freq = chi2.sf(-2 * (ll(x, n, 0.05) - ll(x, n, x / n)), 1)
    pares = np.zeros((2, 2))
    np.add.at(pares, (f[:-1], f[1:]), 1)
    p01 = pares[0, 1] / max(pares[0].sum(), 1)
    p11 = pares[1, 1] / max(pares[1].sum(), 1)
    tot = pares[:, 1].sum() / pares.sum()
    lr = -2 * (ll(pares[:, 1].sum(), pares.sum(), tot) - ll(pares[0, 1], pares[0].sum(), p01) - ll(pares[1, 1], pares[1].sum(), p11))
    return pd.Series(previsto, port.index), x / n, p_freq, chi2.sf(lr, 1)


def sharpe(x):
    x = x - TAXA_CAIXA / S
    return x.mean() / x.std() * np.sqrt(S)


def testar_sinal(R, pesos, comissao):
    """O timing acrescenta valor face a ter SEMPRE a mesma % em caixa?"""
    J = R.dropna()
    P = (1 + J).cumprod()
    vol = J.rolling(6).std()
    vref = J.expanding(30).std()
    grelha = []
    for mom in (13, 26, 39):
        for media in (20, 40, 52):
            for esc in (0.10, 0.15, 0.25):
                zm = ((P / P.shift(mom) - 1) / esc).clip(-1.5, 1.5)
                zs = ((P / P.rolling(media).mean() - 1) / (esc * 2 / 3)).clip(-1.5, 1.5)
                zv = ((vref - vol) / (vref * 0.4)).clip(-1.5, 1.5)
                conv = (0.6 + (0.4 * zm + 0.4 * zs + 0.2 * zv) / 1.5 * 0.4).clip(0.2, 1.0)
                alvo = (conv * pesos).iloc[52::4].reindex(J.index).ffill().shift(1).dropna()  # decide hoje, executa depois
                j = J.loc[alvo.index]
                custo = alvo.diff().abs().sum(axis=1).fillna(0) * comissao
                expo = alvo.sum(axis=1)
                est = (alvo * j).sum(axis=1) + (1 - expo) * TAXA_CAIXA / S - custo
                fixo = expo.mean() * (j @ pesos) + (1 - expo.mean()) * TAXA_CAIXA / S
                grelha.append((mom, media, esc, sharpe(est) - sharpe(fixo), est, fixo))
    difs = np.array([g[3] for g in grelha])
    base = next(g for g in grelha if g[:3] == (26, 40, 0.15))
    est, fixo = base[4].values, base[5].values
    rng = np.random.default_rng(1)
    boot = []
    for _ in range(2000):
        ini = rng.integers(0, len(est) - 13, len(est) // 13)
        i = (ini[:, None] + np.arange(13)).ravel()
        boot.append(sharpe(est[i]) - sharpe(fixo[i]))
    return base[3], np.percentile(boot, [2.5, 97.5]), (difs > 0).mean()


def auditar(dados, pesos, saldos, caixa, aporte, anos, tolerancia, imposto, comissao):
    R, notas = construir(dados)
    J = R.dropna()
    total = saldos.sum() + caixa
    inicial = saldos + caixa * pesos
    res = {"notas": notas + [f"Risco estimado em {len(J)} semanas comuns ({J.index[0]:%Y-%m} a {J.index[-1]:%Y-%m})."]}

    cov = J.cov().values * S
    res["contrib"] = pesos * (cov @ pesos) / (pesos @ cov @ pesos)
    res["vol"] = float(np.sqrt(pesos @ cov @ pesos))
    res["stress"] = cenarios_stress(R, saldos, caixa)

    linhas, figs = [], {}
    for nome, g in CENARIOS.items():
        final, mdd, custo, traj = simular(J, pesos, inicial, aporte * (1 - comissao), anos, g)
        investido = total + aporte * 12 * anos
        liquido = final - np.maximum(final - investido, 0) * imposto
        real = liquido / (1 + INFLACAO) ** anos
        inv_real = total + sum(aporte / (1 + INFLACAO) ** (m / 12) for m in range(12 * anos))
        linhas.append({"Cenário": nome, "Mau caso (5%)": np.percentile(real, 5), "Mediana": np.median(real),
                       "Investido": inv_real, "P(perder)": np.mean(real < inv_real),
                       "Queda típica": np.median(mdd), "P(queda > limite)": np.mean(mdd < -tolerancia)})
        figs[nome] = traj
    res["sim"] = linhas

    fig, ax = plt.subplots(figsize=(8, 4.5))
    eixo = np.arange(1, anos + 1)
    for (nome, t), cor in zip(figs.items(), ["#d62728", "#1f77b4", "#2ca02c"]):
        ax.plot(eixo, t[:, 1], color=cor, label=f"{nome} (mediana)")
    ax.fill_between(eixo, figs["Base"][:, 0], figs["Base"][:, 2], alpha=0.15, label="Base: 90%")
    ax.set_title("Património em euros de hoje, antes de impostos")
    ax.set_xlabel("Anos"); ax.legend(); ax.grid(alpha=0.3)
    res["fig_sim"] = png(fig)

    port = J @ pesos
    prev, taxa, pf, pi = var_fora_amostra(port)
    res["var"] = (taxa, pf, pi)
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(port.index, port * 100, color="gray", lw=0.7, label="Retorno semanal")
    ax.plot(prev.index, prev * 100, color="#d62728", lw=1.2, label="VaR 95% previsto antes")
    ax.legend(); ax.grid(alpha=0.3); ax.set_title("Modelo de risco fora da amostra (%)")
    res["fig_var"] = png(fig)
    res["sinal"] = testar_sinal(R, pesos, comissao)

    # plano do mês: só compras, para o que está mais abaixo do alvo
    disp = aporte + caixa
    falta = np.maximum((saldos.sum() + disp) * pesos - saldos, 0)
    res["ordens"] = disp * falta / falta.sum()

    pior = min(v for _, v in res["stress"])
    base, mau = linhas[1], linhas[0]
    dif, ic, frac = res["sinal"]
    res["checks"] = [
        (pior >= -tolerancia, f"Pior cenário de stress {pior:.0%} (limite -{tolerancia:.0%})"),
        (base["P(queda > limite)"] <= 0.10, f"Probabilidade de queda além do limite: {base['P(queda > limite)']:.0%} (máx. 10%)"),
        (mau["P(perder)"] <= 0.35, f"No cenário mau, probabilidade de perder poder de compra: {mau['P(perder)']:.0%} (máx. 35%)"),
        (bool(np.all(res["contrib"] <= 2 * pesos + 0.02)), "Nenhum ativo pesa no risco mais do dobro do que pesa no dinheiro"),
        (pf > 0.05 and pi > 0.05, f"Modelo de risco fora da amostra: {taxa:.1%} de falhas (esperado 5%)"),
    ]
    return res


def png(fig):
    b = io.BytesIO()
    fig.savefig(b, format="png", dpi=140, bbox_inches="tight")
    plt.close(fig)
    return b.getvalue()


def relatorio(res, pesos):
    """Lista de secções (título, linhas, imagem) usada no ecrã e no PDF."""
    dif, ic, frac = res["sinal"]
    passou = sum(ok for ok, _ in res["checks"])
    ver = "PASSA" if passou == len(res["checks"]) else "NÃO PASSA"
    sinal = "há indício de valor" if ic[0] > 0 and frac > 0.8 else "NÃO há prova de que o timing acrescente valor"
    return [
        (f"Veredito: {ver} ({passou}/{len(res['checks'])})", [f"{'[OK]   ' if ok else '[FALHA]'} {t}" for ok, t in res["checks"]], None),
        ("Stress test", [f"{n}: {v:.1%}" for n, v in res["stress"]], None),
        ("Cenários futuros (EUR de hoje, após imposto)",
         [f"{l['Cenário']}: mediana {l['Mediana']:,.0f} | mau caso {l['Mau caso (5%)']:,.0f} | investido {l['Investido']:,.0f} | "
          f"P(perder) {l['P(perder)']:.0%} | queda típica {l['Queda típica']:.0%}" for l in res["sim"]], res["fig_sim"]),
        ("Orçamento de risco", [f"Volatilidade anual: {res['vol']:.1%}"] +
         [f"{n}: {p:.0%} do dinheiro, {c:.0%} do risco" for n, p, c in zip(N, pesos, res["contrib"])], None),
        ("Validação do modelo de risco", [f"Falhas do VaR 95%: {res['var'][0]:.1%}",
         f"p-valor da frequência (Kupiec): {res['var'][1]:.2f}", f"p-valor de falhas seguidas (Christoffersen): {res['var'][2]:.2f}"], res["fig_var"]),
        ("Signal Stacking em julgamento", [f"Diferença de Sharpe vs. mesma caixa fixa: {dif:+.2f}",
         f"Intervalo de confiança 95%: [{ic[0]:+.2f} ; {ic[1]:+.2f}]", f"Variantes da regra que ganham: {frac:.0%} de 27",
         f"Conclusão: {sinal}", "(versão semanal da regra, sem impostos sobre as vendas)"], None),
        ("Ordens deste mês", [f"{n}: {e:.2f} EUR" for n, e in zip(N, res["ordens"])], None),
        ("Dados e limites", res["notas"] + ["Retornos futuros são pressupostos. Não modela falência da corretora, liquidez nem impostos por ativo.",
                                          "Não é aconselhamento financeiro."], None),
    ]


def criar_pdf(seccoes):
    pdf = FPDF()
    pdf.set_auto_page_break(True, 15)
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 15)
    pdf.cell(0, 10, "Auditoria de Risco do Portfólio", new_x="LMARGIN", new_y="NEXT")
    for titulo, linhas, img in seccoes:
        pdf.set_font("Helvetica", "B", 11)
        pdf.ln(3)
        pdf.multi_cell(0, 6, titulo, new_x="LMARGIN", new_y="NEXT")
        pdf.set_font("Helvetica", "", 9)
        for l in linhas:
            pdf.multi_cell(0, 5, l, new_x="LMARGIN", new_y="NEXT")
        if img:
            pdf.image(io.BytesIO(img), w=180)
    return bytes(pdf.output())


st.set_page_config(page_title="Auditoria de Portfólio", page_icon="📉")
st.title("Auditoria de Portfólio")
st.caption("Tenta partir a carteira antes de o mercado o fazer. Não é aconselhamento financeiro.")

with st.form("dados"):
    pesos, saldos = [], []
    for nome, peso in zip(N, [60, 20, 10, 10]):
        a, b = st.columns(2)
        pesos.append(a.number_input(f"{nome}: peso alvo (%)", 0, 100, peso))
        saldos.append(b.number_input(f"{nome}: saldo atual (EUR)", 0.0, value=0.0))
    caixa = st.number_input("Caixa (EUR)", 0.0, value=0.0)
    aporte = st.number_input("Aporte mensal (EUR)", 10.0, value=100.0)
    anos = st.slider("Horizonte (anos)", 3, 20, 10)
    tol = st.slider("Queda máxima que aguentas sem vender (%)", 10, 60, 30)
    imposto = st.number_input("Imposto sobre ganhos no fim (%)", 0.0, 50.0, 28.0)
    comissao = st.number_input("Comissão por operação (%)", 0.0, 2.0, 0.1, step=0.05)
    ok = st.form_submit_button("Auditar", type="primary", width="stretch")

if ok:
    st.session_state.pop("out", None)
    if sum(pesos) != 100:
        st.error(f"Os pesos somam {sum(pesos)}%. Têm de somar 100%.")
    elif sum(saldos) + caixa <= 0:
        st.error("Preenche pelo menos um saldo ou a caixa.")
    else:
        try:
            with st.spinner("A tentar partir a tua carteira (1 a 2 minutos)..."):
                tickers = [t for t, _ in REAL.values()] + list(PROXY.values()) + ["EURUSD=X"]
                dados = {t: baixar(t) for t in tickers}
                w = np.array(pesos) / 100
                res = auditar(dados, w, np.array(saldos), caixa, aporte, anos, tol / 100, imposto / 100, comissao / 100)
                sec = relatorio(res, w)
                st.session_state.out = (sec, criar_pdf(sec))
        except Exception as e:
            st.error(f"Erro: {e}")

if "out" in st.session_state:
    seccoes, pdf = st.session_state.out
    st.download_button("Descarregar PDF", pdf, "auditoria.pdf", "application/pdf", on_click="ignore", width="stretch")
    for titulo, linhas, img in seccoes:
        st.subheader(titulo)
        st.code("\n".join(linhas), language=None, wrap_lines=True)
        if img:
            st.image(img, width="stretch")
