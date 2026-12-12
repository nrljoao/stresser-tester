# ==============================================================================
# CÉLULA 1: PAINEL DE CONTROLO & DOWNLOAD SEGURO (SPYL / VHYL / O / BTC)
# ==============================================================================
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import yfinance as yf
import time
import warnings
warnings.filterwarnings("ignore")

plt.style.use("default")

ATIVOS = ["CSPX.AS", "VHYL.AS", "O", "BTC-USD"]
NOMES  = ["SPYL", "VHYL", "O", "BTC"]
MOEDAS = ["EUR", "EUR", "USD", "USD"]
PESOS  = np.array([0.60, 0.20, 0.10, 0.10])

SALDO_ATUAL_EUR = {
    "SPYL": 0.0,
    "VHYL": 0.0,
    "O":    0.0,
    "BTC":  0.0
}

APORTE_MENSAL    = 100.0
ANOS_PROJECAO    = 20
INFLACAO_ANUAL   = 0.025
TAXA_LIVRE_RISCO = 0.03
COMISSAO         = 0.001   # 0.1% por compra/venda: ajusta à tua corretora
# NOTA: CSPX.AS é usado como substituto histórico do SPYL (mesmo índice, fundo diferente)

globals().update(PARAMS)  # valores escolhidos na app
assert np.isclose(np.sum(PESOS), 1.0), "ERRO: Os PESOS têm de somar 1.0!"

series_dict = SERIES
raw_data = pd.DataFrame(series_dict).sort_index().ffill().dropna()
# Só dias de bolsa: o BTC ao fim de semana não pode criar dias falsos nos ETFs
raw_data = raw_data.loc[raw_data.index.intersection(series_dict["CSPX.AS"].index)]

prices_eur = pd.DataFrame(index=raw_data.index)
for ticker, nome, moeda in zip(ATIVOS, NOMES, MOEDAS):
    prices_eur[nome] = raw_data[ticker] / raw_data["EURUSD=X"] if moeda == "USD" else raw_data[ticker]

returns_eur = prices_eur.pct_change().dropna()
print(f"Dados prontos! {prices_eur.index[0].strftime('%Y-%m-%d')} até {prices_eur.index[-1].strftime('%Y-%m-%d')} ({len(prices_eur)} dias úteis).")

#%% CELULA
# ==============================================================================
# CÉLULA 2: DIAGNÓSTICO DE RISCO, CORRELAÇÃO DE CAUDA & DECOMPOSIÇÃO DE EULER
# ==============================================================================
cov_anual = returns_eur.cov() * 252
ret_anual_ativos = returns_eur.mean() * 252
vol_anual_ativos = returns_eur.std() * np.sqrt(252)

ret_port = np.sum(ret_anual_ativos * PESOS)
vol_port = np.sqrt(np.dot(PESOS.T, np.dot(cov_anual, PESOS)))
sharpe_port = (ret_port - TAXA_LIVRE_RISCO) / vol_port
div_ratio = np.sum(PESOS * vol_anual_ativos) / vol_port

mctr = np.dot(cov_anual, PESOS) / vol_port
pct_risco = ((PESOS * mctr) / vol_port) * 100

df_risco = pd.DataFrame({
    "Peso Capital (%)": PESOS * 100,
    "Contrib. Risco (%)": np.round(pct_risco, 2),
    "Vol. Individual (%)": np.round(vol_anual_ativos * 100, 2)
}, index=NOMES)

limite_crise = np.percentile(returns_eur.iloc[:, 0], 5)
corr_normal = returns_eur.corr()
corr_crise = returns_eur[returns_eur.iloc[:, 0] <= limite_crise].corr()

print("=== DIAGNÓSTICO INSTITUCIONAL DO PORTFÓLIO (EM EUROS) ===")
print(f"Retorno Anualizado: {ret_port:.2%} | Volatilidade: {vol_port:.2%} | Sharpe: {sharpe_port:.2f} | Div. Ratio: {div_ratio:.2f}\n")
print(df_risco.to_string())

fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))
sns.heatmap(corr_normal, annot=True, cmap="RdYlGn_r", vmin=-1, vmax=1, fmt=".2f", ax=axes[0])
axes[0].set_title("Correlação (Dias Normais)")
sns.heatmap(corr_crise, annot=True, cmap="RdYlGn_r", vmin=-1, vmax=1, fmt=".2f", ax=axes[1])
axes[1].set_title(f"Correlação nos 5% Piores Dias ({NOMES[0]})")
df_risco[["Peso Capital (%)", "Contrib. Risco (%)"]].plot(kind="bar", ax=axes[2], color=["#1f77b4", "#ff7f0e"], rot=0)
axes[2].set_title("Peso do Capital vs. Peso do Risco")
axes[2].grid(axis="y", alpha=0.3)
plt.tight_layout(); plt.savefig("grafico_risco.png", dpi=150); plt.show()

#%% CELULA
# ==============================================================================
# CÉLULA 3: BACKTEST HISTÓRICO EM EUROS (DCA FIXO vs SMART DCA vs GOLDEN CROSS)
# ==============================================================================
sma50, sma200 = prices_eur.rolling(50).mean(), prices_eur.rolling(200).mean()
p_bt, s50_bt, s200_bt = prices_eur.iloc[200:].copy(), sma50.iloc[200:].copy(), sma200.iloc[200:].copy()
dias_aporte = p_bt.groupby(p_bt.index.to_period("M")).head(1).index
n_ativos = len(NOMES)

u_fixo, u_smart, u_gc, cash_gc = np.zeros(n_ativos), np.zeros(n_ativos), np.zeros(n_ativos), np.zeros(n_ativos)
h_fixo, h_smart, h_gc, h_inv = [], [], [], []

def drawdown_twr(valor, investido):
    """Retorno sem o efeito dos aportes: (índice, max drawdown em %)."""
    aporte = investido.diff().fillna(investido.iloc[0])
    r = ((valor - aporte) / valor.shift(1) - 1).replace([np.inf, -np.inf], np.nan).fillna(0)
    indice = (1 + r).cumprod()
    return indice, (indice / indice.cummax().clip(lower=1) - 1).min() * 100
total_inv = 0.0

for i in range(len(p_bt)):
    dt, p_hoje = p_bt.index[i], p_bt.iloc[i].values
    if dt in dias_aporte:
        total_inv += APORTE_MENSAL
        u_fixo += (APORTE_MENSAL * PESOS * (1 - COMISSAO)) / p_hoje
        val_atual = u_smart * p_hoje
        if np.sum(val_atual) == 0:
            ap_smart = APORTE_MENSAL * PESOS
        else:
            val_ideal = (np.sum(val_atual) + APORTE_MENSAL) * PESOS
            defice = np.maximum(0, val_ideal - val_atual)
            ap_smart = (defice / np.sum(defice)) * APORTE_MENSAL if np.sum(defice) > 0 else APORTE_MENSAL * PESOS
        u_smart += ap_smart * (1 - COMISSAO) / p_hoje
        cash_gc += APORTE_MENSAL * PESOS
    # Golden/Death Cross por ESTADO: tendência de alta = investido, de baixa = caixa
    for j in range(n_ativos):
        alta = s50_bt.iloc[i, j] > s200_bt.iloc[i, j]
        if alta and cash_gc[j] > 0:
            u_gc[j] += cash_gc[j] * (1 - COMISSAO) / p_hoje[j]; cash_gc[j] = 0.0
        elif not alta and u_gc[j] > 0:
            cash_gc[j] += u_gc[j] * p_hoje[j] * (1 - COMISSAO); u_gc[j] = 0.0
    h_fixo.append(np.sum(u_fixo * p_hoje)); h_smart.append(np.sum(u_smart * p_hoje))
    h_gc.append(np.sum(u_gc * p_hoje) + np.sum(cash_gc)); h_inv.append(total_inv)

df_bt = pd.DataFrame({"Investido": h_inv, "1. DCA Fixo + Hold": h_fixo, "2. Smart DCA": h_smart, "3. Golden/Death Cross": h_gc}, index=p_bt.index)
resumo_bt = []
print(f"=== BACKTEST HISTÓRICO EM EUROS (Investido: {total_inv:,.2f} EUR) ===\n")
for col in df_bt.columns[1:]:
    vf = df_bt[col].iloc[-1]; ret = ((vf - total_inv) / total_inv) * 100
    _, mdd = drawdown_twr(df_bt[col], df_bt["Investido"])
    linha = f"{col}: {vf:,.2f} EUR ({ret:+.2f}%) | Max Drawdown: {mdd:.2f}%"
    resumo_bt.append(linha); print(linha)

plt.figure(figsize=(11, 5))
for col in df_bt.columns[1:]: plt.plot(df_bt.index, df_bt[col], label=col, linewidth=1.8)
plt.plot(df_bt.index, df_bt["Investido"], label="Capital Investido", linestyle="--", color="gray")
plt.title(f"Backtest Histórico em Euros ({APORTE_MENSAL:.0f} EUR/mês)"); plt.ylabel("Património (EUR)"); plt.legend(); plt.grid(True, alpha=0.3)
plt.tight_layout(); plt.savefig("grafico_backtest.png", dpi=150); plt.show()

#%% CELULA
# ==============================================================================
# CÉLULA 4: FRONTEIRA EFICIENTE DE MARKOWITZ & GRÁFICO UNDERWATER
# ==============================================================================
cov_anual = returns_eur.cov() * 252
ret_anual_ativos = returns_eur.mean() * 252
ret_port = np.sum(ret_anual_ativos * PESOS)
vol_port = np.sqrt(np.dot(PESOS.T, np.dot(cov_anual, PESOS)))
sharpe_port = (ret_port - TAXA_LIVRE_RISCO) / vol_port

np.random.seed(42)
n_sims_mk = 5000
res_mk = np.zeros((3, n_sims_mk))
pesos_mk = []
mean_opt = np.minimum(ret_anual_ativos, 0.18)

for i in range(n_sims_mk):
    w = np.random.random(len(NOMES)); w /= np.sum(w); pesos_mk.append(w)
    r = np.sum(mean_opt * w); v = np.sqrt(np.dot(w.T, np.dot(cov_anual, w)))
    res_mk[0, i], res_mk[1, i], res_mk[2, i] = r, v, (r - TAXA_LIVRE_RISCO) / v

idx_sharpe = np.argmax(res_mk[2])
ret_opt_atual = np.sum(mean_opt * PESOS)
sugestao_mk = " | ".join([f"{n}: {p:.1%}" for n, p in zip(NOMES, pesos_mk[idx_sharpe])])

print("=== OTIMIZAÇÃO DE MARKOWITZ ===")
sharpe_port_mk = (ret_opt_atual - TAXA_LIVRE_RISCO) / vol_port
print("(Ambos com retornos esperados limitados a 18%/ano)")
print(f"Tua Carteira: Sharpe {sharpe_port_mk:.2f} | Máximo Sharpe: {res_mk[2, idx_sharpe]:.2f} -> {sugestao_mk}")

port_daily = returns_eur @ PESOS
wealth = (1 + port_daily).cumprod()
dd = (wealth - wealth.cummax()) / wealth.cummax()

fig, axes = plt.subplots(1, 2, figsize=(14, 4.8))
sc = axes[0].scatter(res_mk[1], res_mk[0], c=res_mk[2], cmap="viridis", alpha=0.45, s=12)
plt.colorbar(sc, ax=axes[0], label="Sharpe Ratio")
axes[0].scatter(vol_port, ret_opt_atual, color="red", marker="*", s=220, label="Tua Carteira")
axes[0].scatter(res_mk[1, idx_sharpe], res_mk[0, idx_sharpe], color="gold", edgecolor="black", marker="D", s=100, label="Máximo Sharpe")
axes[0].set_title("Fronteira Eficiente de Markowitz"); axes[0].legend(); axes[0].grid(True, alpha=0.3)

axes[1].fill_between(dd.index, dd * 100, 0, color="#d62728", alpha=0.45)
axes[1].plot(dd.index, dd * 100, color="#b22222", linewidth=1)
axes[1].set_title(f"Gráfico Underwater (Max Drawdown: {dd.min()*100:.2f}%)"); axes[1].grid(True, alpha=0.3)
plt.tight_layout(); plt.savefig("grafico_markowitz_dd.png", dpi=150); plt.show()

#%% CELULA
# ==============================================================================
# CÉLULA 5: SIMULAÇÃO MONTE CARLO BLOCK BOOTSTRAP + INTERVALOS DE PREVISÃO
# ==============================================================================
ret_mensal_port = (prices_eur.resample("ME").last().pct_change().dropna() @ PESOS).values
meses, bloco, n_sims_mc = ANOS_PROJECAO * 12, 6, 2000
np.random.seed(42)
traj_nom = np.zeros((meses + 1, n_sims_mc))
max_idx = len(ret_mensal_port) - bloco + 1

for s in range(n_sims_mc):
    serie = []
    while len(serie) < meses:
        idx = np.random.randint(0, max_idx)
        serie.extend(ret_mensal_port[idx : idx + bloco])
    serie = np.array(serie[:meses])
    saldo = 0.0
    for m in range(1, meses + 1):
        saldo = (saldo + APORTE_MENSAL * (1 - COMISSAO)) * (1 + serie[m - 1])
        traj_nom[m, s] = saldo

fator_inf = (1 + INFLACAO_ANUAL) ** (np.arange(meses + 1) / 12)
traj_real = traj_nom / fator_inf[:, None]
finais_reais = traj_real[-1, :]
total_investido_futuro = APORTE_MENSAL * meses
investido_real = np.sum(APORTE_MENSAL / fator_inf[:-1])  # aportes em euros de hoje

ic95_inf, ic95_sup = np.percentile(finais_reais, [2.5, 97.5])
ic90_inf, ic90_sup = np.percentile(finais_reais, [5.0, 95.0])
ic50_inf, ic50_sup = np.percentile(finais_reais, [25.0, 75.0])
p50_val = np.percentile(finais_reais, 50)

media_real = np.mean(finais_reais)
erro_padrao = np.std(finais_reais, ddof=1) / np.sqrt(n_sims_mc)
ic95_media_inf = media_real - 1.96 * erro_padrao
ic95_media_sup = media_real + 1.96 * erro_padrao

resumo_mc_ic = [
    f"Mediana Real (P50): {p50_val:,.2f} EUR | Média Real: {media_real:,.2f} EUR (IC 95% Média: [{ic95_media_inf:,.2f} ; {ic95_media_sup:,.2f}] EUR)",
    f"Previsão 50% (P25 a P75 — Cenário Central): [{ic50_inf:,.2f} EUR  a  {ic50_sup:,.2f} EUR]",
    f"Previsão 90% (P5 a P95 — Cenário Amplo):    [{ic90_inf:,.2f} EUR  a  {ic90_sup:,.2f} EUR]",
    f"Previsão 95% (P2.5 a P97.5 — Cauda Total):  [{ic95_inf:,.2f} EUR  a  {ic95_sup:,.2f} EUR]"
]

print(f"=== SIMULAÇÃO MONTE CARLO ({n_sims_mc} SIMULAÇÕES | {ANOS_PROJECAO} ANOS | PODER DE COMPRA REAL) ===")
print(f"Investido: {total_investido_futuro:,.2f} EUR ({investido_real:,.2f} em euros de hoje) | Prob. Lucro Real: {np.mean(finais_reais > investido_real)*100:.1f}%\n")
for linha in resumo_mc_ic:
    print("  • " + linha)

eixo_anos = np.linspace(0, ANOS_PROJECAO, meses + 1)
plt.figure(figsize=(11.5, 5.2))
plt.fill_between(eixo_anos, np.percentile(traj_real, 2.5, axis=1), np.percentile(traj_real, 97.5, axis=1),
                 color="#1f77b4", alpha=0.12, label="Previsão 95% (P2.5 a P97.5)")
plt.fill_between(eixo_anos, np.percentile(traj_real, 25, axis=1), np.percentile(traj_real, 75, axis=1),
                 color="#2ca02c", alpha=0.30, label="Previsão 50% / Interquartil (P25 a P75)")
plt.plot(eixo_anos, np.percentile(traj_real, 50, axis=1), color="#1b7837", linewidth=2.5, label=f"Mediana Real P50 ({p50_val:,.0f} EUR)")
plt.plot(eixo_anos, np.mean(traj_real, axis=1), color="#d95f02", linestyle=":", linewidth=1.8, label=f"Média Real ({media_real:,.0f} EUR)")
plt.plot(eixo_anos, np.concatenate([[0], np.cumsum(APORTE_MENSAL / fator_inf[:-1])]), linestyle="--", color="black", label="Capital Investido")
plt.title(f"Monte Carlo Block Bootstrap a {ANOS_PROJECAO} Anos com Intervalos de Previsão (50% e 95%)")
plt.xlabel("Anos"); plt.ylabel("Património Real (EUR de hoje)"); plt.legend(loc="upper left"); plt.grid(True, alpha=0.3)
plt.tight_layout(); plt.savefig("grafico_montecarlo.png", dpi=150); plt.show()

#%% CELULA
# ==============================================================================
# CÉLULA 6: SIGNAL STACKING V2.1 (Z-SCORE + INPUT INTERATIVO DE PÓLVORA SECA)
# ==============================================================================
entrada_caixa = input("Quanto tens acumulado em CAIXA na corretora hoje (EUR)? [Enter = 0]: ").strip().replace(",", ".")
CAIXA_DISPONIVEL_HOJE = float(entrada_caixa) if entrada_caixa else 0.0
print(f"Saldo de pólvora seca registado: {CAIXA_DISPONIVEL_HOJE:.2f} EUR\n")

inicio_ss = 205
p_ss = prices_eur.iloc[inicio_ss:].copy()
sma200_ss = prices_eur.rolling(200).mean()
dias_mes_ss = p_ss.groupby(p_ss.index.to_period("M")).head(1).index
n_ativos = len(NOMES)
vol_hist_ref = returns_eur.std() * np.sqrt(252)
vol_ate_data = returns_eur.expanding(min_periods=30).std() * np.sqrt(252)  # sem ver o futuro

def conviccao_sinal(ret_6m, dist_sma, vol_30d, vol_ref):
    z_mom = np.clip(ret_6m / 0.15, -1.5, 1.5)
    z_sma = np.clip(dist_sma / 0.10, -1.5, 1.5)
    z_vol = np.clip((vol_ref - vol_30d) / (vol_ref * 0.40), -1.5, 1.5)
    score = 0.40 * z_mom + 0.40 * z_sma + 0.20 * z_vol
    return np.clip(0.60 + (score / 1.5) * 0.40, 0.20, 1.00)

def executar_stack(u, cash, preco, conv):
    """Um mês de Signal Stacking. Serve para 1 carteira ou para muitas simulações."""
    valor = u * preco
    total = valor.sum(axis=-1) + cash + APORTE_MENSAL
    pesos = PESOS * conv
    rebal = (np.abs(pesos - valor / total[..., None]).sum(axis=-1) > 0.12) | (u.sum(axis=-1) == 0)
    custo = np.abs(total[..., None] * pesos - valor).sum(axis=-1) * COMISSAO
    alvo = (total - custo)[..., None] * pesos
    cash_r = total - alvo.sum(axis=-1) - np.abs(alvo - valor).sum(axis=-1) * COMISSAO
    compra = APORTE_MENSAL * pesos
    cash_n = cash + APORTE_MENSAL - compra.sum(axis=-1)
    u_novo = np.where(rebal[..., None], alvo / preco, u + compra * (1 - COMISSAO) / preco)
    return u_novo, np.where(rebal, cash_r, cash_n), rebal

u_dca_ref, u_stack, cash_stack = np.zeros(n_ativos), np.zeros(n_ativos), 0.0
hist_dca_ref, hist_stack, hist_inv_ss, conviccao_log = [], [], [], []
total_inv_ss, trocas_ss = 0.0, 0

for i in range(len(p_ss)):
    dt, p_hoje, idx_g = p_ss.index[i], p_ss.iloc[i].values, inicio_ss + i
    if dt in dias_mes_ss:
        total_inv_ss += APORTE_MENSAL
        u_dca_ref += (APORTE_MENSAL * PESOS * (1 - COMISSAO)) / p_hoje
        ret_6m = ((prices_eur.iloc[idx_g] / prices_eur.iloc[idx_g - 126]) - 1.0).values
        dist_sma = ((prices_eur.iloc[idx_g] / sma200_ss.iloc[idx_g]) - 1.0).values
        vol_30d = (returns_eur.iloc[idx_g - 30 : idx_g].std() * np.sqrt(252)).values
        conviccao = conviccao_sinal(ret_6m, dist_sma, vol_30d, vol_ate_data.iloc[idx_g - 1].values)
        conviccao_log.append(conviccao)
        u_stack, cash_stack, rebal = executar_stack(u_stack, cash_stack, p_hoje, conviccao)
        cash_stack = float(cash_stack); trocas_ss += int(rebal)
    hist_dca_ref.append(np.sum(u_dca_ref * p_hoje))
    hist_stack.append(np.sum(u_stack * p_hoje) + cash_stack)
    hist_inv_ss.append(total_inv_ss)

df_ss = pd.DataFrame({"Investido": hist_inv_ss, "DCA Fixo (60/20/10/10)": hist_dca_ref, "Signal Stacking V2 (Z-Score)": hist_stack}, index=p_ss.index)
resumo_ss = []
print("=== SIGNAL STACKING V2.1 vs. DCA FIXO ===\n")
for col in df_ss.columns[1:]:
    vf = df_ss[col].iloc[-1]; lucro = ((vf - total_inv_ss) / total_inv_ss) * 100
    indice, mdd = drawdown_twr(df_ss[col], df_ss["Investido"])
    cagr = (indice.iloc[-1] ** (252 / len(indice)) - 1) * 100
    calmar = cagr / abs(mdd) if mdd != 0 else 0
    linha_ss = f"{col:32s}: {vf:9,.2f} EUR ({lucro:+6.1f}%) | Max DD: {mdd:6.2f}% | Calmar: {calmar:.2f}"
    resumo_ss.append(linha_ss); print(linha_ss)

ultima_conv = conviccao_log[-1]
conv_ponderada = np.sum(PESOS * ultima_conv)
pesos_hoje = PESOS * ultima_conv
caixa_alvo_pct = 1.0 - np.sum(pesos_hoje)

if conv_ponderada >= 0.75 and CAIXA_DISPONIVEL_HOJE > 0:
    regime_txt = "DISPARO DE LIQUIDEZ (Convicção Alta >= 75% — Usar Caixa Acumulada!)"
    capital_a_usar = APORTE_MENSAL + CAIXA_DISPONIVEL_HOJE
    pesos_execucao = pesos_hoje / np.sum(pesos_hoje)
    nova_caixa_mes = 0.0
    caixa_final_est = 0.0
else:
    regime_txt = "ACUMULAÇÃO CAUTELOSA (Manter Pólvora Seca / Reforçar Reserva)"
    capital_a_usar = APORTE_MENSAL
    pesos_execucao = pesos_hoje
    nova_caixa_mes = APORTE_MENSAL * caixa_alvo_pct
    caixa_final_est = CAIXA_DISPONIVEL_HOJE + nova_caixa_mes

ordens_hoje_txt = []
print(f"\n=== PLANO DE EXECUÇÃO MENSAL (Aporte: {APORTE_MENSAL:.0f} EUR | Caixa Atual: {CAIXA_DISPONIVEL_HOJE:.2f} EUR) ===")
print(f"Regime Atual: {regime_txt} (Convicção Global: {conv_ponderada:.1%})\n")

for nome, p_base, conv, p_exec in zip(NOMES, PESOS, ultima_conv, pesos_execucao):
    euros = capital_a_usar * p_exec
    ordens_hoje_txt.append(f"{nome}: {euros:.2f} EUR (Convicção {conv:.0%})")
    print(f"  COMPRAR {nome:5s} | Convicção: {conv:5.0%} -> Ordem: {euros:6.2f} EUR")

print("-" * 62)
if nova_caixa_mes > 0:
    print(f"  GUARDAR CAIXA | + {nova_caixa_mes:5.2f} EUR este mês -> Novo Saldo Pólvora Seca: {caixa_final_est:6.2f} EUR")
    ordens_hoje_txt.append(f"GUARDAR CAIXA: +{nova_caixa_mes:.2f} EUR (Total Acumulado: {caixa_final_est:.2f} EUR)")
else:
    print(f"  LIBERTAR CAIXA| Usar todos os {CAIXA_DISPONIVEL_HOJE:.2f} EUR guardados + {APORTE_MENSAL:.0f} EUR novos!")
    ordens_hoje_txt.append(f"LIBERTAR CAIXA: {CAIXA_DISPONIVEL_HOJE:.2f} EUR usados nas compras acima")

fig, axes = plt.subplots(2, 1, figsize=(12, 7.2), gridspec_kw={"height_ratios": [2.2, 1]})
axes[0].plot(df_ss.index, df_ss["Signal Stacking V2 (Z-Score)"], color="#2ca02c", linewidth=2.1, label="Signal Stacking V2")
axes[0].plot(df_ss.index, df_ss["DCA Fixo (60/20/10/10)"], color="#1f77b4", linewidth=1.6, alpha=0.85, label="DCA Fixo")
axes[0].plot(df_ss.index, df_ss["Investido"], linestyle="--", color="gray", linewidth=1.2, label="Capital Investido")
axes[0].set_title("Signal Stacking V2.1 vs. DCA Fixo — Carteira Real (SPYL / VHYL / O / BTC)"); axes[0].legend(); axes[0].grid(True, alpha=0.3)
df_conv = pd.DataFrame(conviccao_log, index=dias_mes_ss, columns=NOMES).T * 100
sns.heatmap(df_conv, cmap="RdYlGn", cbar=True, cbar_kws={"label": "Convicção (%)"}, vmin=20, vmax=100, ax=axes[1])
axes[1].set_title("Mapa de Convicção Contínua (%) por Ativo"); axes[1].set_xticks([])
plt.tight_layout(); plt.savefig("grafico_signal_stacking_v2.png", dpi=150); plt.show()

#%% CELULA
# ==============================================================================
# CÉLULA 7: SIMULAÇÃO PATRIMONIAL REAL (10A PASSADOS + 10A FUTUROS COM PREVISÃO 95%)
# ==============================================================================
ANOS_FUTURO = 10
saldos_hoje_vec = np.array([SALDO_ATUAL_EUR[n] for n in NOMES], dtype=float)
patrimonio_hoje = np.sum(saldos_hoje_vec) + CAIXA_DISPONIVEL_HOJE

inicio_ret = 205
p_ret = prices_eur.iloc[inicio_ret:].copy()
sma200_ret = prices_eur.rolling(200).mean()
dias_mes_ret = p_ret.groupby(p_ret.index.to_period("M")).head(1).index
vol_hist_ref = returns_eur.std() * np.sqrt(252)
n_ativos = len(NOMES)

p_dia0 = p_ret.iloc[0].values
u_dca_10y = (patrimonio_hoje * PESOS) / p_dia0
u_ss_10y  = (patrimonio_hoje * PESOS) / p_dia0
cash_ss_10y = 0.0
serie_dca_10y, serie_ss_10y, serie_inv_10y = [], [], []
total_inv_10y = patrimonio_hoje

# PASSADO
for i in range(len(p_ret)):
    dt, p_hoje, idx_g = p_ret.index[i], p_ret.iloc[i].values, inicio_ret + i
    if dt in dias_mes_ret:
        total_inv_10y += APORTE_MENSAL
        u_dca_10y += (APORTE_MENSAL * PESOS * (1 - COMISSAO)) / p_hoje
        conv = conviccao_sinal((prices_eur.iloc[idx_g] / prices_eur.iloc[idx_g - 126] - 1).values,
                               (prices_eur.iloc[idx_g] / sma200_ret.iloc[idx_g] - 1).values,
                               (returns_eur.iloc[idx_g - 30 : idx_g].std() * np.sqrt(252)).values,
                               vol_ate_data.iloc[idx_g - 1].values)
        u_ss_10y, cash_ss_10y, _ = executar_stack(u_ss_10y, cash_ss_10y, p_hoje, conv)
        cash_ss_10y = float(cash_ss_10y)
    serie_dca_10y.append(np.sum(u_dca_10y * p_hoje))
    serie_ss_10y.append(np.sum(u_ss_10y * p_hoje) + cash_ss_10y)
    serie_inv_10y.append(total_inv_10y)

# FUTURO: blocos de 6 meses de retornos DIÁRIOS; sinais iguais aos do passado
meses_fut = ANOS_FUTURO * 12
n_sims, bloco_d, dias_mes, aquec = 1000, 126, 21, 200
n_dias = meses_fut * dias_mes
rng = np.random.default_rng(42)
R = returns_eur.values
n_blocos = int(np.ceil(n_dias / bloco_d))
inicios = rng.integers(0, len(R) - bloco_d + 1, size=(n_blocos, n_sims))
idx_dias = (inicios[:, None, :] + np.arange(bloco_d)[None, :, None]).reshape(-1, n_sims)[:n_dias]

# os primeiros 201 dias são história real (para os sinais de hoje)
hist_p = prices_eur.values[-(aquec + 1):]
hist_r = R[-(aquec + 1):]
ret_sim = np.concatenate([np.repeat(hist_r[:, None, :], n_sims, axis=1), R[idx_dias]])
preco_sim = np.concatenate([np.repeat(hist_p[:, None, :], n_sims, axis=1),
                            hist_p[-1] * np.cumprod(1 + R[idx_dias], axis=0)])

traj_fut_dca = np.zeros((meses_fut + 1, n_sims))
traj_fut_ss  = np.zeros((meses_fut + 1, n_sims))
traj_fut_dca[0] = traj_fut_ss[0] = patrimonio_hoje

p0 = preco_sim[aquec]
u_d = (saldos_hoje_vec + CAIXA_DISPONIVEL_HOJE * PESOS) / p0
u_s = saldos_hoje_vec / p0
c_s = np.full(n_sims, CAIXA_DISPONIVEL_HOJE)
vol_ref = vol_hist_ref.values

for m in range(1, meses_fut + 1):
    t = aquec + m * dias_mes
    p = preco_sim[t]
    conv = conviccao_sinal(p / preco_sim[t - 126] - 1,
                           p / preco_sim[t - 199 : t + 1].mean(axis=0) - 1,
                           ret_sim[t - 29 : t + 1].std(axis=0, ddof=1) * np.sqrt(252),
                           vol_ref)
    u_d = u_d + APORTE_MENSAL * PESOS * (1 - COMISSAO) / p
    u_s, c_s, _ = executar_stack(u_s, c_s, p, conv)
    traj_fut_dca[m] = (u_d * p).sum(axis=1)
    traj_fut_ss[m]  = (u_s * p).sum(axis=1) + c_s

fator_inf = (1 + INFLACAO_ANUAL) ** (np.arange(meses_fut + 1) / 12)
real_fut_dca = traj_fut_dca / fator_inf[:, None]
real_fut_ss  = traj_fut_ss  / fator_inf[:, None]
total_inv_fut = patrimonio_hoje + (APORTE_MENSAL * meses_fut)

ss_ic95_inf, ss_ic95_sup = np.percentile(real_fut_ss[-1, :], [2.5, 97.5])
ss_ic50_inf, ss_ic50_sup = np.percentile(real_fut_ss[-1, :], [25, 75])
ss_p50 = np.percentile(real_fut_ss[-1, :], 50)
dca_p50 = np.percentile(real_fut_dca[-1, :], 50)

print(f"=== SIMULAÇÃO REAL: PASSADO (~10A) vs. FUTURO (+10A PARTINDO DE {patrimonio_hoje:,.2f} EUR) ===")
print(f"Mediana Real +10 Anos (P50): Signal Stacking V2 = {ss_p50:,.2f} EUR | DCA Fixo = {dca_p50:,.2f} EUR")
print(f"Previsão 50% Signal Stacking (P25-P75): [{ss_ic50_inf:,.2f} EUR  a  {ss_ic50_sup:,.2f} EUR]")
print(f"Previsão 95% Signal Stacking (P2.5-P97.5): [{ss_ic95_inf:,.2f} EUR  a  {ss_ic95_sup:,.2f} EUR]")

fig, axes = plt.subplots(1, 2, figsize=(15, 5.2))
axes[0].plot(p_ret.index, serie_ss_10y, color="#2ca02c", linewidth=2.0, label="Signal Stacking V2")
axes[0].plot(p_ret.index, serie_dca_10y, color="#1f77b4", linewidth=1.6, label="DCA Fixo (60/20/10/10)")
axes[0].plot(p_ret.index, serie_inv_10y, linestyle="--", color="gray", label="Capital Investido")
axes[0].set_title(f"PASSADO: Começando há ~10 anos com {patrimonio_hoje:.2f} EUR")
axes[0].set_ylabel("Património (EUR)"); axes[0].legend(); axes[0].grid(True, alpha=0.3)

eixo_fut = np.linspace(0, ANOS_FUTURO, meses_fut + 1)
axes[1].fill_between(eixo_fut, np.percentile(real_fut_ss, 2.5, axis=1), np.percentile(real_fut_ss, 97.5, axis=1), color="#1f77b4", alpha=0.10, label="Previsão 95%")
axes[1].fill_between(eixo_fut, np.percentile(real_fut_ss, 25, axis=1), np.percentile(real_fut_ss, 75, axis=1), color="#2ca02c", alpha=0.28, label="Previsão 50%")
axes[1].plot(eixo_fut, np.percentile(real_fut_ss, 50, axis=1), color="#1b7837", linewidth=2.3, label="Signal Stacking Mediana (P50)")
axes[1].plot(eixo_fut, np.percentile(real_fut_dca, 50, axis=1), color="#1f77b4", linewidth=1.8, linestyle="-.", label="DCA Fixo Mediana (P50)")
axes[1].plot(eixo_fut, patrimonio_hoje + np.concatenate([[0], np.cumsum(APORTE_MENSAL / fator_inf[1:])]), linestyle="--", color="black", label="Capital Investido")
axes[1].set_title(f"FUTURO (+{ANOS_FUTURO} Anos previsão 50% e 95% | Base: {patrimonio_hoje:.2f} EUR)")
axes[1].set_xlabel("Anos a partir de hoje"); axes[1].set_ylabel("Património Real (EUR de hoje)"); axes[1].legend(loc="upper left"); axes[1].grid(True, alpha=0.3)
plt.tight_layout(); plt.savefig("grafico_passado_futuro.png", dpi=150); plt.show()

#%% CELULA
# ==============================================================================
# CÉLULA 8: STRESS TEST (CRISES REAIS, CHOQUES, VaR / CVaR, TESTE DE KUPIEC)
# ==============================================================================
from scipy.stats import chi2

saldos = np.array([SALDO_ATUAL_EUR[n] for n in NOMES], dtype=float)
total_hoje = saldos.sum() + CAIXA_DISPONIVEL_HOJE
pesos_reais = saldos / total_hoje           # o que tens hoje (caixa não sofre choque)
resumo_stress = []
def mostra(t):
    print(t); resumo_stress.append(t.strip())

mostra(f"A) CRISES REAIS (pesos-alvo, sem aportes) | EUR sobre {total_hoje:.2f} EUR")
for nome, ini, fim in [("Covid 2020", "2020-02-19", "2020-03-23"), ("Ano 2022", "2022-01-01", "2022-12-31")]:
    j = prices_eur.loc[ini:fim]
    if len(j) < 2:
        mostra(f"  {nome}: sem dados"); continue
    w = (j / j.iloc[0]) @ PESOS
    queda = (w / w.cummax() - 1).min()
    mostra(f"  {nome:14s}: pior queda {queda:7.1%} ({queda * total_hoje:8.2f} EUR)")

mostra("B) CHOQUES HIPOTÉTICOS (na carteira de hoje)")
CHOQUES = {  #                 SPYL   VHYL    O      BTC
    "Crash de ações":        [-0.35, -0.30, -0.35, -0.50],
    "Colapso cripto":        [-0.05, -0.03,  0.00, -0.70],
    "Subida de juros":       [-0.15, -0.10, -0.30, -0.35],
    "Tudo cai junto":        [-0.35, -0.30, -0.40, -0.70],
}
for nome, ch in CHOQUES.items():
    perda = np.dot(saldos, ch)
    mostra(f"  {nome:16s}: {perda / total_hoje:7.1%} ({perda:8.2f} EUR)")

mostra("C) VaR / CVaR HISTÓRICO (pesos-alvo, perdas)")
diario = returns_eur @ PESOS
mensal = (1 + diario).resample("ME").prod() - 1
for rotulo, serie in [("1 dia", diario), ("1 mês", mensal)]:
    for conf in (0.95, 0.99):
        q = serie.quantile(1 - conf)
        cvar = serie[serie <= q].mean()
        mostra(f"  {rotulo} {conf:.0%}: VaR {-q:6.2%} | CVaR {-cvar:6.2%}")

mostra("D) O VaR 95% ACERTA? (janela móvel de 250 dias, teste de Kupiec)")
var_prev = diario.rolling(250).quantile(0.05).shift(1)
falhas = (diario < var_prev)[var_prev.notna()]
n, x = len(falhas), int(falhas.sum())
taxa = x / n
lr = -2 * ((n - x) * np.log(0.95) + x * np.log(0.05) - (n - x) * np.log(1 - taxa) - x * np.log(taxa))
p_valor = chi2.sf(lr, 1)
mostra(f"  Falhas: {taxa:.1%} dos dias (esperado 5%) | p-valor {p_valor:.3f} -> " + ("OK" if p_valor > 0.05 else "modelo mal calibrado"))

plt.figure(figsize=(11, 4.5))
plt.plot(diario.index, diario * 100, color="gray", linewidth=0.7, label="Retorno diário")
plt.plot(var_prev.index, var_prev * 100, color="#d62728", linewidth=1.6, label="VaR 95% previsto")
plt.title("VaR 95% móvel vs. retornos reais (%)"); plt.legend(); plt.grid(alpha=0.3)
plt.tight_layout(); plt.savefig("grafico_stress.png", dpi=150); plt.show()

#%% CELULA
# ==============================================================================
# CÉLULA 9 (FINAL): RELATÓRIO PDF COMPLETO — INCLUI STRESS TEST
# ==============================================================================
import os
import base64
from datetime import datetime
from IPython.display import display, HTML

from fpdf import FPDF

def limpar_txt(texto):
    return texto.replace("€", "EUR").replace("—", "-").encode("latin-1", "replace").decode("latin-1")

class RelatorioPDF(FPDF):
    def header(self):
        self.set_font("Helvetica", "B", 13); self.set_text_color(20, 40, 70)
        self.cell(0, 8, limpar_txt("AUDITORIA QUANTITATIVA DE PORTFÓLIO — SPYL / VHYL / O / BTC"), ln=True)
        self.set_font("Helvetica", "", 8.5); self.set_text_color(110, 110, 110)
        self.cell(0, 5, limpar_txt(f"Gerado em {datetime.now().strftime('%Y-%m-%d %H:%M')} | Carteira Real: {patrimonio_hoje:,.2f} EUR | Aporte: {APORTE_MENSAL:.0f} EUR"), ln=True)
        self.line(10, 24, 200, 24); self.ln(5)

    def footer(self):
        self.set_y(-12); self.set_font("Helvetica", "I", 8); self.set_text_color(130, 130, 130)
        self.cell(0, 8, f"Página {self.page_no()}", align="C")

pdf = RelatorioPDF()
pdf.set_auto_page_break(auto=True, margin=15)

pdf.add_page()
pdf.set_font("Helvetica", "B", 11); pdf.set_text_color(20, 40, 70)
pdf.cell(0, 7, limpar_txt("1. Diagnóstico de Risco & Decomposição de Euler"), ln=True)
pdf.set_font("Helvetica", "", 9); pdf.set_text_color(30, 30, 30)
pdf.cell(0, 5.5, limpar_txt(f"Retorno Anualizado: {ret_port:.2%} | Volatilidade: {vol_port:.2%} | Sharpe: {sharpe_port:.2f} | Div. Ratio: {div_ratio:.2f}"), ln=True)
pdf.ln(2); pdf.image("grafico_risco.png", x=10, w=190); pdf.ln(4)

pdf.set_font("Helvetica", "B", 11); pdf.set_text_color(20, 40, 70)
pdf.cell(0, 7, limpar_txt("2. Backtest Histórico em Euros"), ln=True)
pdf.set_font("Helvetica", "", 9); pdf.set_text_color(30, 30, 30)
for l in resumo_bt: pdf.cell(0, 5.5, limpar_txt(f"  - {l}"), ln=True)
pdf.ln(2); pdf.image("grafico_backtest.png", x=12, w=185)

pdf.add_page()
pdf.set_font("Helvetica", "B", 11); pdf.set_text_color(20, 40, 70)
pdf.cell(0, 7, limpar_txt("3. Fronteira Eficiente de Markowitz & Drawdown Histórico"), ln=True)
pdf.set_font("Helvetica", "", 9); pdf.set_text_color(30, 30, 30)
pdf.cell(0, 5.5, limpar_txt(f"Alocação Ótima Sugerida (Max Sharpe): {sugestao_mk}"), ln=True)
pdf.ln(2); pdf.image("grafico_markowitz_dd.png", x=10, w=190); pdf.ln(4)

pdf.set_font("Helvetica", "B", 11); pdf.set_text_color(20, 40, 70)
pdf.cell(0, 7, limpar_txt(f"4. Simulação Monte Carlo ({ANOS_PROJECAO} Anos) & Intervalos de Previsão"), ln=True)
pdf.set_font("Helvetica", "", 8.8); pdf.set_text_color(30, 30, 30)
for l_mc in resumo_mc_ic: pdf.cell(0, 5.2, limpar_txt(f"  - {l_mc}"), ln=True)
pdf.ln(2); pdf.image("grafico_montecarlo.png", x=12, w=185)

pdf.add_page()
pdf.set_font("Helvetica", "B", 11); pdf.set_text_color(20, 40, 70)
pdf.cell(0, 7, limpar_txt(f"5. Simulação Patrimonial Real: Passado (~10A) vs. Futuro (+10A | Base: {patrimonio_hoje:,.2f} EUR)"), ln=True)
pdf.set_font("Helvetica", "", 9); pdf.set_text_color(30, 30, 30)
pdf.cell(0, 5.5, limpar_txt(f"Mediana Real +10 Anos (P50): Signal Stacking V2 = {ss_p50:,.2f} EUR | DCA Fixo = {dca_p50:,.2f} EUR"), ln=True)
pdf.cell(0, 5.5, limpar_txt(f"Previsão 50% Signal Stacking: [{ss_ic50_inf:,.2f} ; {ss_ic50_sup:,.2f}] EUR | Previsão 95%: [{ss_ic95_inf:,.2f} ; {ss_ic95_sup:,.2f}] EUR"), ln=True)
pdf.ln(3); pdf.image("grafico_passado_futuro.png", x=10, w=190)

pdf.add_page()
pdf.set_font("Helvetica", "B", 11); pdf.set_text_color(20, 40, 70)
pdf.cell(0, 7, limpar_txt("6. Signal Stacking V2.1 & Plano de Execução Mensal"), ln=True)
pdf.set_font("Helvetica", "", 9); pdf.set_text_color(30, 30, 30)
for l_ss in resumo_ss: pdf.cell(0, 5.5, limpar_txt(f"  - {l_ss}"), ln=True)
pdf.ln(2); pdf.set_font("Helvetica", "B", 9.5)
pdf.cell(0, 6, limpar_txt(f"Ordens Exatas do Mês (Aporte: {APORTE_MENSAL:.0f} EUR | Caixa Anterior: {CAIXA_DISPONIVEL_HOJE:.2f} EUR):"), ln=True)
pdf.set_font("Helvetica", "", 9)
for ord_t in ordens_hoje_txt: pdf.cell(0, 5.5, limpar_txt(f"  * {ord_t}"), ln=True)
pdf.ln(3); pdf.image("grafico_signal_stacking_v2.png", x=10, w=190)

pdf.add_page()
pdf.set_font("Helvetica", "B", 11); pdf.set_text_color(20, 40, 70)
pdf.cell(0, 7, limpar_txt("7. Stress Test"), ln=True)
pdf.set_font("Helvetica", "", 9); pdf.set_text_color(30, 30, 30)
for l_st in resumo_stress: pdf.cell(0, 5.5, limpar_txt(l_st), ln=True)
pdf.ln(3); pdf.image("grafico_stress.png", x=10, w=190)

nome_pdf = f"relatorio_portfolio_{datetime.now().strftime('%Y_%m')}.pdf"
pdf.output(nome_pdf)
