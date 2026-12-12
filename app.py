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

# CATÁLOGO: ticker, moeda, substituto (USD) antes de o ETF existir,
# retorno anual em EUR [mau, base, bom] e choques [crash ações, colapso cripto, juros, euro +20%]
ATIVOS = {
    "SPYL":            ("CSPX.AS", "EUR", "SPY", [0.03, 0.065, 0.09], [-.40, -.05, -.20, -.17]),
    "VHYL":            ("VHYL.AS", "EUR", "VYM", [0.03, 0.06, 0.08],  [-.38, -.03, -.15, -.14]),
    "O":               ("O",       "USD", None,  [0.02, 0.06, 0.08],  [-.40, 0, -.35, -.17]),
    "BTC":             ("BTC-USD", "USD", None,  [-0.10, 0.08, 0.25], [-.60, -.80, -.40, -.17]),
    "Nasdaq 100":      ("SXRV.DE", "EUR", "QQQ", [0.02, 0.08, 0.12],  [-.50, -.08, -.30, -.17]),
    "Semicondutores":  ("VVSM.DE", "EUR", "SMH", [-0.02, 0.09, 0.15], [-.60, -.10, -.35, -.17]),
    "Obrigações euro": ("EUNH.DE", "EUR", None,  [0.01, 0.03, 0.04],  [.03, 0, -.15, 0]),
    "Ouro":            ("4GLD.DE", "EUR", "GLD", [0.0, 0.04, 0.07],   [-.10, 0, -.10, -.17]),
    "IA e Big Data":   ("XAIX.DE", "EUR", "QQQ", [-0.02, 0.09, 0.14], [-.55, -.10, -.35, -.17]),
    "Defesa":          ("DFEN.DE", "EUR", "ITA", [0.01, 0.08, 0.12],  [-.35, -.02, -.12, -.14]),
    "Palantir":        ("PLTR",    "USD", None,  [-0.20, 0.08, 0.25], [-.70, -.20, -.50, -.17]),
    "IonQ":            ("IONQ",    "USD", None,  [-0.30, 0.05, 0.30], [-.75, -.20, -.55, -.17]),
    "Rigetti":         ("RGTI",    "USD", None,  [-0.35, 0.03, 0.30], [-.80, -.20, -.60, -.17]),
    "D-Wave":          ("QBTS",    "USD", None,  [-0.35, 0.03, 0.30], [-.80, -.20, -.60, -.17]),
    "IBM":             ("IBM",     "USD", None,  [0.01, 0.06, 0.09],  [-.35, -.02, -.15, -.17]),
    "Saúde mundial":   ("XDWH.DE", "EUR", "XLV", [0.02, 0.065, 0.09], [-.28, -.02, -.10, -.14]),
    "Biotecnologia":   ("2B70.DE", "EUR", "IBB", [-0.01, 0.07, 0.11], [-.40, -.08, -.30, -.17]),
}
# datas das fusões SPAC: antes disso o preço era de uma "casca" vazia e falseia o risco
DESDE = {"IonQ": "2021-10-01", "Rigetti": "2022-03-02", "D-Wave": "2022-08-08"}
PRESETS = {
    "Crescimento longo prazo (o meu)": {"SPYL": 60, "VHYL": 20, "O": 10, "BTC": 10},
    "Tecnologia": {"Nasdaq 100": 60, "Semicondutores": 25, "SPYL": 15},
    "Dividendos": {"VHYL": 50, "SPYL": 30, "O": 20},
    "Defensivo": {"Obrigações euro": 40, "SPYL": 30, "VHYL": 15, "Ouro": 15},
    "Só S&P 500 (referência)": {"SPYL": 100},
    "Inteligência Artificial": {"IA e Big Data": 50, "Semicondutores": 30, "Nasdaq 100": 20},
    "Guerra e Defesa": {"Defesa": 70, "Palantir": 30},
    "Computação Quântica (especulativo)": {"IonQ": 25, "Rigetti": 15, "D-Wave": 15, "IBM": 25, "Nasdaq 100": 20},
    "Saúde e Farmacêuticas": {"Saúde mundial": 75, "Biotecnologia": 25},
    "Personalizado": None,
}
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


def construir(dados, nomes):
    """Retornos semanais em EUR: ativo real quando existe, substituto antes disso."""
    fx, cols, notas = dados["EURUSD=X"], {}, []
    for n in nomes:
        t, moeda, proxy = ATIVOS[n][:3]
        r = semanal(dados[t], fx if moeda == "USD" else None)
        if n in DESDE:
            r = r[r.index >= DESDE[n]]
            notas.append(f"{n}: só conta desde {DESDE[n]} (antes era uma SPAC)")
        if proxy:
            p = semanal(dados[proxy], fx)
            junto = pd.concat([r, p], axis=1).dropna()
            notas.append(f"{n}: antes de {r.index[0]:%Y-%m} usa {proxy} (correlação semanal {junto.corr().iloc[0, 1]:.2f})")
            r = r.combine_first(p)
        cols[n] = r
    R = pd.DataFrame(cols).sort_index()
    base = [n for n in nomes if n != "BTC"]
    if base:
        R = R[R[base].notna().all(axis=1)]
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
    k = J.shape[1]
    par = [garch(J[:, i]) for i in range(k)]
    hs = np.column_stack([filtro(J[:, i] - J[:, i].mean(), *par[i]) for i in range(k)])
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


def cenarios_stress(R, f, caixa):
    """f = fração da carteira em cada ativo; caixa = fração em caixa."""
    out = []
    for nome, ini, fim in [("Crise 2008", "2007-10-01", "2009-03-13"), ("Covid 2020", "2020-02-14", "2020-03-27"),
                           ("Inflação 2022", "2022-01-01", "2022-10-14")]:
        j = R.loc[ini:fim]
        if len(j) < 4 or j.index[0] > pd.Timestamp(ini) + pd.Timedelta(days=10):
            out.append((nome + " (sem dados para esta carteira)", None))
            continue
        cam = (1 + j.fillna(0)).cumprod()
        if "BTC" in R.columns and j["BTC"].isna().any():
            cam["BTC"] = np.linspace(1, 0.5, len(j))
            nome += " (BTC assumido -50%)"
        v = np.concatenate([[1.0], cam.values @ f + caixa])
        out.append((nome, (v / np.maximum.accumulate(v) - 1).min()))
    for i, nome in enumerate(["Crash de ações", "Colapso cripto", "Juros disparam", "Euro sobe 20% vs dólar"]):
        out.append((nome, float(sum(x * ATIVOS[n][4][i] for x, n in zip(f, R.columns)))))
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


def auditar(dados, nomes, pesos, saldos, caixa, aporte, anos, tolerancia, imposto, comissao, simulacao):
    R, notas = construir(dados, nomes)
    J = R.dropna()
    total = saldos.sum() + caixa
    inicial = saldos + caixa * pesos
    f = pesos if simulacao or total == 0 else saldos / total  # na simulação o capital está investido
    res = {"nomes": nomes, "simulacao": simulacao,
           "notas": notas + [f"Risco estimado em {len(J)} semanas comuns ({J.index[0]:%Y-%m} a {J.index[-1]:%Y-%m})."]}

    cov = J.cov().values * S
    res["contrib"] = pesos * (cov @ pesos) / (pesos @ cov @ pesos)
    res["vol"] = float(np.sqrt(pesos @ cov @ pesos))
    res["stress"] = cenarios_stress(R, f, 0 if simulacao or total == 0 else caixa / total)

    linhas, figs = [], {}
    for c, nome in enumerate(["Mau", "Base", "Bom"]):
        g = [ATIVOS[n][3][c] for n in nomes]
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
    prev, taxa, pf, pi = var_fora_amostra(port, janela=min(260, max(104, len(port) // 2)))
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

    pior = min(v for _, v in res["stress"] if v is not None)
    base, mau = linhas[1], linhas[0]
    dif, ic, frac = res["sinal"]
    anos_dados = len(J) / S
    res["checks"] = [
        (anos_dados >= 8, f"Histórico comum: {anos_dados:.1f} anos (mín. 8 para confiar)"),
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
    N = res["nomes"]
    """Lista de secções (título, linhas, imagem) usada no ecrã e no PDF."""
    dif, ic, frac = res["sinal"]
    passou = sum(ok for ok, _ in res["checks"])
    ver = "PASSA" if passou == len(res["checks"]) else "NÃO PASSA"
    sinal = "há indício de valor" if ic[0] > 0 and frac > 0.8 else "NÃO há prova de que o timing acrescente valor"
    return [
        (f"Veredito: {ver} ({passou}/{len(res['checks'])})", [f"{'[OK]   ' if ok else '[FALHA]'} {t}" for ok, t in res["checks"]], None),
        ("Stress test", [n if v is None else f"{n}: {v:.1%}" for n, v in res["stress"]], None),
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
        ("Primeira compra" if res["simulacao"] else "Ordens deste mês", [f"{n}: {e:.2f} EUR" for n, e in zip(N, res["ordens"])], None),
        ("Dados e limites", res["notas"] + ["Retornos futuros são pressupostos. Não modela falência da corretora, liquidez nem impostos por ativo.",
                                          "Não é aconselhamento financeiro."], None),
    ]


def criar_pdf(seccoes, subtitulo):
    pdf = FPDF()
    pdf.set_auto_page_break(True, 15)
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 15)
    pdf.cell(0, 10, "Auditoria de Risco do Portfólio", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 10)
    pdf.multi_cell(0, 5, subtitulo, new_x="LMARGIN", new_y="NEXT")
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

preset = st.selectbox("Portfólio", list(PRESETS))
if PRESETS[preset] is None:
    nomes = st.multiselect("Escolhe os ativos", list(ATIVOS), default=["SPYL", "BTC"])
    padrao = {n: 0 for n in nomes}
else:
    nomes, padrao = list(PRESETS[preset]), PRESETS[preset]
simulacao = st.toggle("Simulação (ignorar os meus saldos atuais)", value=True)

with st.form("dados"):
    pesos, saldos = [], []
    for n in nomes:
        if simulacao:
            pesos.append(st.number_input(f"{n}: peso (%)", 0, 100, padrao[n], key=f"p_{preset}_{n}"))
        else:
            a, b = st.columns(2)
            pesos.append(a.number_input(f"{n}: peso (%)", 0, 100, padrao[n], key=f"p_{preset}_{n}"))
            saldos.append(b.number_input(f"{n}: saldo (EUR)", 0.0, value=0.0, key=f"s_{n}"))
    if simulacao:
        capital = st.number_input("Capital inicial (EUR)", 0.0, value=1000.0)
    else:
        caixa = st.number_input("Caixa (EUR)", 0.0, value=0.0)
    aporte = st.number_input("Aporte mensal (EUR)", 10.0, value=100.0)
    anos = st.slider("Horizonte (anos)", 3, 20, 10)
    tol = st.slider("Queda máxima que aguentas sem vender (%)", 10, 60, 30)
    imposto = st.number_input("Imposto sobre ganhos no fim (%)", 0.0, 50.0, 28.0)
    comissao = st.number_input("Comissão por operação (%)", 0.0, 2.0, 0.1, step=0.05)
    ok = st.form_submit_button("Auditar", type="primary", width="stretch")

if ok:
    st.session_state.pop("out", None)
    w = np.array(pesos) / 100
    if simulacao:
        saldos, caixa = [0.0] * len(nomes), capital
    if sum(pesos) != 100:
        st.error(f"Os pesos somam {sum(pesos)}%. Têm de somar 100%.")
    elif not simulacao and sum(saldos) + caixa <= 0:
        st.error("Preenche um saldo ou a caixa, ou liga o modo simulação.")
    else:
        try:
            with st.spinner("A tentar partir a carteira (1 a 2 minutos)..."):
                tickers = [ATIVOS[n][0] for n in nomes] + [ATIVOS[n][2] for n in nomes if ATIVOS[n][2]] + ["EURUSD=X"]
                dados = {t: baixar(t) for t in tickers}
                res = auditar(dados, nomes, w, np.array(saldos, dtype=float), caixa, aporte, anos,
                              tol / 100, imposto / 100, comissao / 100, simulacao)
                sec = relatorio(res, w)
                sub = f"{preset}: " + ", ".join(f"{n} {p}%" for n, p in zip(nomes, pesos))
                sub += f" | {'Simulação' if simulacao else 'Carteira real'} | {aporte:.0f} EUR/mês, {anos} anos"
                st.session_state.out = (sec, criar_pdf(sec, sub), sub)
        except Exception as e:
            st.error(f"Erro: {e}")

if "out" in st.session_state:
    seccoes, pdf, resumo = st.session_state.out
    st.info(resumo)
    st.download_button("Descarregar PDF", pdf, "auditoria.pdf", "application/pdf", on_click="ignore", width="stretch")
    for titulo, linhas, img in seccoes:
        st.subheader(titulo)
        st.code("\n".join(linhas), language=None, wrap_lines=True)
        if img:
            st.image(img, width="stretch")
