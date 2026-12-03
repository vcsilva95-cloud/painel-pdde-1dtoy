"""PDDE didática para o caso 1dtoy e o app Streamlit existente."""

import json
from datetime import date
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.optimize import linprog
from pysddp_adapter import treinar

# Parâmetros de rede da versão anterior do painel, embutidos sem novos JSONs.
VOLUME = (0.0, 1000.0)  # hm3
Q_MAX = 50.0            # m3/s
G_H_MAX = 50.0          # MW
DEFLUENCIA_MAX = 50.0   # m3/s
RHO = 1.0             # MW por (m3/s)
UTE_MAX = (15.0, 15.0)  # MW
UTE_CUSTO = (5.0, 10.0) # por MWh


def carregar_1dtoy(pasta=None):
    raiz = Path(pasta) if pasta is not None else Path(__file__).resolve().parent
    if not (raiz / "stages.json").is_file() and (raiz / "1dtoy" / "stages.json").is_file():
        raiz = raiz / "1dtoy"

    def ler_json(nome):
        return json.loads((raiz / nome).read_text(encoding="utf-8-sig"))

    def ler_stats(nome, entidade, media, desvio, ids, entidade_id=None):
        candidatos = [p / n for p in (raiz, raiz / "scenarios")
                      for n in (nome.replace(".csv", ".parquet"), nome, nome.replace(".csv", " (1).csv"))]
        caminho = next((p for p in candidatos if p.is_file()), None)
        if caminho is None:
            raise FileNotFoundError(f"Não foram encontradas as estatísticas de {nome} (CSV ou Parquet).")
        if caminho.suffix == ".parquet":
            df = pd.read_parquet(caminho, engine="pyarrow")
        else:
            with caminho.open(encoding="utf-8-sig") as arquivo:
                separador = ";" if ";" in arquivo.readline() else ","
            df = pd.read_csv(caminho, sep=separador, encoding="utf-8-sig")
        df.columns = df.columns.str.strip()
        colunas = [entidade, "stage_id", media, desvio]
        faltantes = [c for c in colunas if c not in df.columns]
        if faltantes:
            raise ValueError(f"{nome}: colunas ausentes: {', '.join(faltantes)}.")
        for c in colunas:
            df[c] = pd.to_numeric(df[c].astype(str).str.replace(",", ".", regex=False), errors="raise")
        if entidade_id is not None:
            df = df.loc[df[entidade] == entidade_id]
        if df[entidade].nunique() != 1:
            raise ValueError(f"{nome}: deve haver dados de uma única entidade do 1dtoy.")
        df = df.set_index("stage_id", verify_integrity=True).reindex(ids)
        valores = df[[media, desvio]].to_numpy(dtype=float)
        if not np.isfinite(valores).all() or (valores[:, 1] < 0).any():
            raise ValueError(f"{nome}: confira os estágios e os desvios no CSV.")
        return valores

    temporal = ler_json("stages.json")
    estagios = sorted(temporal["stages"], key=lambda e: e["start_date"])
    if not estagios or any(len(e["blocks"]) != 1 for e in estagios):
        raise ValueError("O 1dtoy precisa de um bloco de carga por estágio.")
    ids = [e["id"] for e in estagios]
    if len(set(ids)) != len(ids):
        raise ValueError("Há IDs de estágio duplicados em stages.json.")
    inicial, = ler_json("initial_conditions.json")["storage"]
    pen = ler_json("penalties.json")
    cfg = ler_json("config.json")
    tr = cfg.get("training", {})
    aflu = ler_stats("inflow_seasonal_stats.csv", "hydro_id", "mean_m3s", "std_m3s", ids, inicial["hydro_id"])
    carga = ler_stats("load_seasonal_stats.csv", "bus_id", "mean_mw", "std_mw", ids)
    base = date.fromisoformat(estagios[0]["start_date"])
    taxa = float(temporal.get("policy_graph", {}).get("annual_discount_rate", 0))
    etapas = []
    for i, e in enumerate(estagios):
        dias = (date.fromisoformat(e["start_date"]) - base).days
        etapas.append(dict(id=e["id"], data=e["start_date"], horas=float(e["blocks"][0]["hours"]),
                           aberturas=int(e["num_openings"]), desconto=(1 + taxa) ** (-dias / 365),
                           aflu=aflu[i], carga=carga[i]))
    seg = pen["bus"]["deficit_segments"]
    if not seg or seg[-1].get("depth_mw") is not None:
        raise ValueError("A última faixa de déficit em penalties.json deve ser ilimitada (null).")
    return dict(etapas=etapas, volume_inicial=float(inicial["value_hm3"]), pen=pen,
                n_iter=next((int(r["limit"]) for r in tr.get("stopping_rules", [])
                             if r.get("type") == "iteration_limit"), 128),
                n_forward=int(tr.get("selection", {}).get("forward_passes", 1)),
                n_sim=int(cfg.get("simulation", {}).get("selection", {}).get("num_scenarios", 100)),
                seed=int(tr.get("scenario_source", {}).get("seed") or 0)
                if "seed" in tr.get("scenario_source", {}) else 42)


def _resolver(caso, etapa, volume, abertura, cortes):
    aflu, carga = abertura
    k = 0.0036 * etapa["horas"]  # m3/s -> hm3 no estagio
    ph, pb = caso["pen"]["hydro"], caso["pen"]["bus"]
    seg = pb["deficit_segments"]

    # x: q, spill, UTE1, UTE2, Vfinal, FCF, excesso, folga defluencia, deficits.
    custos = np.array([ph["turbined_cost"], ph["spillage_cost"], *UTE_CUSTO, 0, 0,
                       pb["excess_cost"], ph["outflow_violation_above_cost"],
                       *[s["cost"] for s in seg]], dtype=float)
    custos *= etapa["horas"] * etapa["desconto"]
    objetivo = custos.copy()
    objetivo[5] = 1.0

    n = len(custos)
    eq = np.zeros((2, n))
    eq[0, [0, 2, 3, 6]] = [RHO, 1, 1, -1]
    eq[0, 8:] = 1
    eq[1, [0, 1, 4]] = [k, k, 1]

    ub = np.zeros((1 + len(cortes), n))
    ub[0, [0, 1, 7]] = [1, 1, -1]
    rhs = [DEFLUENCIA_MAX]
    for i, (beta, alfa) in enumerate(cortes, start=1):
        ub[i, [4, 5]] = [beta, -1]
        rhs.append(-alfa)

    limites = [(0, min(Q_MAX, G_H_MAX / RHO)), (0, None), (0, UTE_MAX[0]),
               (0, UTE_MAX[1]), VOLUME, (0, None), (0, None), (0, None)]
    limites += [(0, s.get("depth_mw")) for s in seg]

    sol = linprog(objetivo, A_ub=ub, b_ub=rhs, A_eq=eq,
                  b_eq=[carga, volume + k * aflu], bounds=limites, method="highs")
    if not sol.success:
        raise RuntimeError(f"Estágio {etapa['id']}: {sol.message}")

    x = sol.x
    return dict(objetivo=float(sol.fun), dual_volume=float(sol.eqlin.marginals[1]),
                custo_estagio=float(custos @ x), custo_futuro_estimado=float(x[5]),
                volume_inicial_hm3=volume, volume_final_hm3=float(x[4]),
                afluencia_m3s=aflu, carga_mw=carga, turbinamento_m3s=float(x[0]),
                vertimento_m3s=float(x[1]), geracao_hidro_mw=float(RHO * x[0]),
                ute1_mw=float(x[2]), ute2_mw=float(x[3]), deficit_mw=float(x[8:].sum()))


def validar_aberturas_cobre(dados, etapas):
    colunas = ["estagio", "abertura", "afluencia_m3s", "carga_mw"]
    if not set(colunas).issubset(dados):
        raise ValueError("Informe as colunas estagio, abertura, afluencia_m3s e carga_mw.")
    tabela = dados[colunas].apply(pd.to_numeric, errors="raise")
    if tabela.empty or not np.isfinite(tabela.to_numpy(dtype=float)).all():
        raise ValueError("Tabela vazia ou com valores não finitos.")
    for c in ("estagio", "abertura"):
        if ((tabela[c] < 0) | (tabela[c] % 1 != 0) | (tabela[c] >= 2**31)).any():
            raise ValueError(f"{c}: use identificadores inteiros não negativos.")
        tabela[c] = tabela[c].astype(int)
    if tabela.duplicated(["estagio", "abertura"]).any() or (tabela.carga_mw < 0).any():
        raise ValueError("Abertura duplicada no mesmo estágio ou carga negativa.")
    esperados = {e["id"]: e["aberturas"] for e in etapas}
    encontrados = tabela.groupby("estagio").size().to_dict()
    if encontrados != esperados:
        raise ValueError(f"Contagens por estágio diferentes do 1dtoy: {encontrados}; esperado {esperados}.")
    if "probabilidade" in dados:
        pesos = pd.to_numeric(dados.probabilidade, errors="raise").to_numpy()
        if not np.allclose(pesos, 1 / tabela.estagio.map(esperados).to_numpy(), rtol=0, atol=1e-10):
            raise ValueError("O adaptador aceita apenas aberturas equiprováveis por estágio.")
    ordem = {e["id"]: i for i, e in enumerate(etapas)}
    return tabela.assign(_ordem=tabela.estagio.map(ordem)).sort_values(
        ["_ordem", "abertura"]).drop(columns="_ordem").reset_index(drop=True)


def executar_pdde(pasta=None, *, n_iter=None, n_forward=None, n_sim=None,
                  seed=None, aberturas_cobre=None):
    caso = carregar_1dtoy(pasta)
    etapas = caso["etapas"]
    n_iter, n_forward, n_sim, seed = [int(caso[k] if v is None else v) for k, v in
        zip(("n_iter", "n_forward", "n_sim", "seed"), (n_iter, n_forward, n_sim, seed))]
    quantidades = [e["aberturas"] for e in etapas]
    if min(n_iter, n_forward, n_sim, *quantidades) < 1 or seed < 0:
        raise ValueError("Use contagens positivas e uma semente não negativa.")
    rng_ab, rng_fw, rng_sim = [np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(3)]

    def sortear(e, n, rng):
        return list(zip(rng.normal(*e["aflu"], size=n),
                        np.maximum(0, rng.normal(*e["carga"], size=n))))

    inicio = perf_counter()
    if aberturas_cobre is None:
        origem = "Sorteio simples da PDDE"
        tabela = pd.DataFrame([dict(estagio=e["id"], abertura=j, afluencia_m3s=a, carga_mw=d)
                              for e, n in zip(etapas, quantidades)
                              for j, (a, d) in enumerate(sortear(e, n, rng_ab), 1)])
    else:
        origem = "Tabela de treinamento do COBRE"
        tabela = validar_aberturas_cobre(aberturas_cobre, etapas)
    linhas = [tabela.loc[tabela.estagio == e["id"]] for e in etapas]
    aberturas = [list(g[["afluencia_m3s", "carga_mw"]].itertuples(index=False, name=None)) for g in linhas]
    ids = [g.abertura.tolist() for g in linhas]

    def resolver(t, volume, abertura, cortes):
        futuro = [(c["Coefs"][0], c["Termo_Indep"]) for c in cortes if c["Estagio"] == t + 1]
        return _resolver(caso, etapas[t], volume, abertura, futuro)

    zinf, zsup, cortes, n_pl, caminhos = treinar(aberturas, caso["volume_inicial"],
                                               n_iter, n_forward, rng_fw, resolver)
    tempo_treino = perf_counter() - inicio
    inicio = perf_counter()
    amostras = [sortear(e, n_sim, rng_sim) for e in etapas]
    resultados = []
    for s in range(n_sim):
        volume = caso["volume_inicial"]
        for t, e in enumerate(etapas):
            res = resolver(t, volume, amostras[t][s], cortes)
            resultados.append(dict(simulacao=s+1, estagio=e["id"], data=e["data"], **res))
            volume = res["volume_final_hm3"]
    tempo_sim = perf_counter() - inicio
    simulacao = pd.DataFrame(resultados)
    trajetorias = pd.DataFrame([
        dict(iteracao=i, trajetoria=j, estagio=etapas[t]["id"], abertura=ids[t][idx])
        for i, rondas in enumerate(caminhos, 1) for j, traj in enumerate(rondas, 1)
        for t, idx in enumerate(traj)])
    return dict(nome="1dtoy | PDDE UFJF (PySDDP)", convergencia=pd.DataFrame(dict(
                    iteracao=range(1, n_iter+1), limite_inferior=zinf, custo_forward_medio=zsup)),
                simulacao=simulacao, aberturas=tabela, origem_aberturas=origem, trajetorias_forward=trajetorias,
                cortes=cortes, n_iter=n_iter, n_forward=n_forward, n_trajetorias_treino=n_iter*n_forward,
                n_sim=n_sim, n_pl_treino=n_pl, n_pl_simulacao=len(resultados), tempo_treino_s=tempo_treino,
                tempo_simulacao_s=tempo_sim, tempo_s=tempo_treino+tempo_sim,
                custo_medio_total=float(simulacao.groupby("simulacao").custo_estagio.sum().mean()))
