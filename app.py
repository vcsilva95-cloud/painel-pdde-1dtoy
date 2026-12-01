import io
import json
import math
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
import plotly.express as px
import streamlit as st


st.set_page_config(
    page_title="1dtoy | PDDE UFJF e COBRE",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    :root { color-scheme: light; }
    .stApp, [data-testid="stAppViewContainer"],
    [data-testid="stHeader"], [data-testid="stSidebar"],
    [data-testid="stSidebarContent"], [data-testid="stToolbar"],
    [data-testid="stForm"], [data-testid="stMetric"],
    [data-testid="stFileUploader"], [data-testid="stFileUploaderDropzone"],
    [data-testid="stFileUploaderFile"], [data-testid="stFileUploaderFileIcon"],
    [data-testid="stAlert"], [data-testid="stAlert"] *,
    [data-testid="stNotification"], [data-testid="stNotification"] *,
    [data-testid="stExpander"] details, [data-testid="stExpander"] summary,
    input, textarea, select, [data-baseweb="input"],
    [data-baseweb="base-input"], [data-baseweb="select"] > div,
    [data-baseweb="popover"] > div, [role="option"], .stApp button {
        background-color: #ffffff !important;
        color: #000000 !important;
    }
    .stApp p, .stApp label, .stApp h1, .stApp h2, .stApp h3,
    .stApp small, .stApp li, [data-testid="stMetricValue"],
    [data-testid="stMetricLabel"], [data-testid="stFileUploaderFile"] * {
        color: #000000 !important;
    }
    [data-testid="stAlert"], [data-testid="stNotification"] {
        border: 1px solid #b8c2cc !important;
    }
    .stApp button:hover, [role="option"]:hover {
        background-color: #eef5fc !important;
    }
    .stApp button:focus-visible, .stApp input:focus-visible {
        outline: 2px solid #1662a5 !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

RAIZ = Path(__file__).resolve().parent
COBRE = shutil.which("cobre")
CORES = ["#1662a5", "#c65f20", "#358353", "#a54277"]

ENTRADAS_COBRE = (
    "config.json",
    "initial_conditions.json",
    "penalties.json",
    "stages.json",
    "system/buses.json",
    "system/hydros.json",
    "system/thermals.json",
    "system/lines.json",
    "system/hydro_production_models.json",
    "scenarios/inflow_seasonal_stats.parquet",
    "scenarios/load_seasonal_stats.parquet",
)


def pasta_caso():
    if (RAIZ / "stages.json").is_file():
        return RAIZ
    if (RAIZ / "1dtoy" / "stages.json").is_file():
        return RAIZ / "1dtoy"
    return RAIZ


def objeto(valor):
    return valor if isinstance(valor, dict) else {}


def ler_json(conteudo, rotulo):
    try:
        dados = json.loads(conteudo.decode("utf-8-sig"))
    except (UnicodeDecodeError, json.JSONDecodeError) as erro:
        raise ValueError(f"{rotulo}: o arquivo não é um JSON válido.") from erro
    if not isinstance(dados, dict):
        raise ValueError(f"{rotulo}: era esperado um objeto JSON.")
    return dados


def inteiro(valor):
    return valor if type(valor) is int and valor >= 0 else None


def segundos(valor):
    if type(valor) in (int, float) and math.isfinite(valor) and valor >= 0:
        return float(valor)
    return None


def formatar(valor):
    if valor is None:
        return "Não informado"
    if isinstance(valor, float):
        return f"{valor:,.3f}".replace(",", "_").replace(".", ",").replace("_", ".")
    return str(valor)


def grafico(fig):
    fig.update_layout(
        template="plotly_white",
        paper_bgcolor="#ffffff",
        plot_bgcolor="#ffffff",
        font=dict(color="#000000"),
        hoverlabel=dict(bgcolor="#ffffff", font_color="#000000"),
        legend_title_text="",
        margin=dict(l=20, r=20, t=55, b=35),
    )
    st.plotly_chart(fig, theme=None, use_container_width=True)


def ler_parquet(opcional, nome, colunas, avisos):
    if opcional is None:
        return pd.DataFrame()
    try:
        dados = pd.read_parquet(io.BytesIO(opcional), engine="pyarrow")
    except Exception as erro:
        avisos.append(f"{nome} não pôde ser lido: {erro}")
        return pd.DataFrame()

    faltam = set(colunas) - set(dados.columns)
    if faltam:
        avisos.append(f"{nome} não tem as colunas: {', '.join(sorted(faltam))}.")
        return pd.DataFrame()

    return dados


def resumo_cobre(treino, simulacao, conv, custos, origem, avisos):
    convergencia = objeto(treino.get("convergence"))
    status_treino = str(treino.get("status", "")).strip().lower()
    status_sim = str(simulacao.get("status", "")).strip().lower()
    motivo = str(convergencia.get("termination_reason", "")).strip().lower()

    if motivo == "error" or status_treino in {"error", "failed"}:
        raise ValueError("O JSON informa que o treinamento terminou com erro.")
    if status_treino == "partial":
        avisos.append("O treinamento foi marcado como parcial.")
    if status_sim in {"partial", "error", "failed"}:
        avisos.append(f"A simulação foi marcada como '{status_sim}'.")

    # Identifica o treinamento pelos dados, sem exigir software == "cobre".
    n_iter = inteiro(objeto(treino.get("iterations")).get("completed"))
    n_iter_parquet = None
    if not conv.empty:
        n_iter_parquet = int(conv["iteration"].dropna().nunique())

    if n_iter is None:
        tem_indicio_treino = any(
            chave in treino
            for chave in ("iterations", "convergence", "bounds", "solve_stats", "configuration")
        )
        if not tem_indicio_treino or not n_iter_parquet:
            campos = ", ".join(sorted(treino)) or "(nenhum)"
            raise ValueError(
                "O primeiro JSON não pôde ser identificado como resultado de "
                "treinamento. Confira se ele veio de training/metadata.json. "
                f"Campos encontrados: {campos}."
            )
        n_iter = n_iter_parquet
        avisos.append("Iterações contadas no arquivo convergence.parquet.")
    elif n_iter_parquet is not None and n_iter != n_iter_parquet:
        avisos.append(
            "A contagem de iterações do JSON difere da do Parquet. "
            "Confira se ambos vieram da mesma rodada."
        )

    cenarios = objeto(simulacao.get("scenarios"))
    if not cenarios and custos.empty:
        campos = ", ".join(sorted(simulacao)) or "(nenhum)"
        raise ValueError(
            "O segundo JSON não contém o bloco scenarios e não há um "
            "scenario_summary.parquet válido para complementar a leitura. "
            "Confira se o JSON veio de simulation/metadata.json. "
            f"Campos encontrados: {campos}."
        )

    n_sim = inteiro(cenarios.get("completed"))
    n_sim_parquet = None
    if not custos.empty:
        n_sim_parquet = int(custos["scenario_id"].dropna().nunique())

    fonte_sim = "simulation/metadata.json"
    if n_sim is None and n_sim_parquet is not None:
        n_sim = n_sim_parquet
        fonte_sim = "cenários presentes em scenario_summary.parquet"
        avisos.append(
            "A quantidade de simulações mostra os cenários presentes no Parquet, "
            "pois o JSON não informa a contagem de concluídas."
        )
    elif n_sim is not None and n_sim_parquet is not None and n_sim != n_sim_parquet:
        avisos.append(
            "O número de simulações no JSON difere do número de cenários no Parquet. "
            "Confira se ambos vieram da mesma rodada."
        )

    forward = inteiro(objeto(treino.get("configuration")).get("forward_passes"))

    return {
        "origem": origem,
        "software": treino.get("software"),
        "versao": treino.get("software_version"),
        "status_treino": status_treino,
        "status_sim": status_sim,
        "tempo_treino_s": segundos(treino.get("duration_seconds")),
        "tempo_simulacao_s": segundos(simulacao.get("duration_seconds")),
        "n_iter": n_iter,
        "n_forward": forward,
        "n_trajetorias_treino": n_iter * forward if forward is not None else None,
        "n_sim": n_sim,
        "fonte_sim": fonte_sim if n_sim is not None else None,
        "n_sim_falhas": inteiro(cenarios.get("failed")),
        "n_pl_treino": inteiro(objeto(treino.get("solve_stats")).get("total_lp_solves")),
        "convergencia": conv,
        "custos": custos,
        "avisos": avisos,
    }


def importar_cobre(treino_bytes, sim_bytes, conv_bytes, custos_bytes, origem):
    treino = ler_json(treino_bytes, "training/metadata.json")
    simulacao = ler_json(sim_bytes, "simulation/metadata.json")
    avisos = []
    conv = ler_parquet(
        conv_bytes, "convergence.parquet", ("iteration", "lower_bound"), avisos
    )
    custos = ler_parquet(
        custos_bytes,
        "scenario_summary.parquet",
        ("scenario_id", "discounted_immediate_cost"),
        avisos,
    )
    return resumo_cobre(treino, simulacao, conv, custos, origem, avisos)


def rodar_cobre(n_iter, n_forward, n_sim, seed, n_aberturas):
    if COBRE is None:
        raise RuntimeError("O executável cobre não está disponível neste servidor.")

    with TemporaryDirectory(prefix="cobre_1dtoy_") as tmp:
        caso_tmp = Path(tmp) / "caso"
        saida = Path(tmp) / "resultados"
        origem = pasta_caso()

        for relativo in ENTRADAS_COBRE:
            fonte = origem / relativo
            if not fonte.is_file():
                fonte = origem / Path(relativo).name
            if not fonte.is_file():
                raise FileNotFoundError(
                    f"Para executar o COBRE neste servidor, falta {relativo}. "
                    "Para apenas importar resultados, esse arquivo não é necessário."
                )

            destino = caso_tmp / relativo
            destino.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(fonte, destino)

        config_path = caso_tmp / "config.json"
        config = ler_json(config_path.read_bytes(), "config.json")
        treino = config.setdefault("training", {})
        selecao = treino.setdefault("selection", {})
        if selecao.get("method") != "sampled":
            raise ValueError("O caso deve estar configurado com treinamento sampled.")
        selecao["forward_passes"] = n_forward
        treino["stopping_rules"] = [{"type": "iteration_limit", "limit": n_iter}]
        treino.setdefault("scenario_source", {})["seed"] = seed
        sim = config.setdefault("simulation", {})
        sim["enabled"] = True
        sim["selection"] = {"method": "sampled", "num_scenarios": n_sim}
        config_path.write_text(json.dumps(config, indent=2), encoding="utf-8")

        if n_aberturas is not None:
            stages_path = caso_tmp / "stages.json"
            stages = ler_json(stages_path.read_bytes(), "stages.json")
            for etapa in stages["stages"]:
                etapa["num_openings"] = n_aberturas
            stages_path.write_text(json.dumps(stages, indent=2), encoding="utf-8")

        processo = subprocess.run(
            [COBRE, "run", str(caso_tmp), "--output", str(saida)],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=240,
            check=False,
        )
        if processo.returncode != 0:
            detalhe = (processo.stderr or processo.stdout).strip()
            raise RuntimeError(detalhe[-2500:] or "O COBRE terminou com erro.")

        def opcional(nome):
            arquivo = saida / nome
            return arquivo.read_bytes() if arquivo.is_file() else None

        return importar_cobre(
            (saida / "training/metadata.json").read_bytes(),
            (saida / "simulation/metadata.json").read_bytes(),
            opcional("training/convergence.parquet"),
            opcional("simulation/scenario_summary.parquet"),
            "Executado no servidor do painel",
        )


st.title("1dtoy | Comparação de PDDE")
st.caption("Despacho hidrotérmico com uma UHE, duas UTEs e uma barra.")

try:
    from modelo import carregar_1dtoy, executar_pdde, validar_aberturas_cobre

    caso = carregar_1dtoy(pasta_caso())
    erro_ufjf = None
except Exception as erro:
    caso = {}
    erro_ufjf = str(erro)

with st.sidebar:
    st.header("Parâmetros do estudo")

    with st.form("parametros"):
        n_iter = st.number_input(
            "Iterações de treinamento", min_value=1,
            value=int(caso.get("n_iter", 128)), step=1,
        )
        n_forward = st.number_input(
            "Trajetórias forward por iteração", min_value=1,
            value=int(caso.get("n_forward", 1)), step=1,
        )
        n_sim = st.number_input(
            "Simulações finais", min_value=1,
            value=int(caso.get("n_sim", 100)), step=1,
        )
        seed = st.number_input(
            "Semente", min_value=0, value=int(caso.get("seed", 42)), step=1,
        )
        usar_cobre = st.radio("Usar mesmas aberturas do modelo COBRE?", ("Não", "Sim"), horizontal=True,
                             help="Não: sorteia a quantidade de stages.json. Sim: usa as aberturas importadas.")
        executar_ufjf = st.form_submit_button("Executar PDDE UFJF")
        executar_oficial = st.form_submit_button(
            "Executar COBRE oficial", disabled=COBRE is None
        )

    st.caption("Esses parâmetros não alteram os resultados importados do COBRE.")

if executar_ufjf and erro_ufjf is None:
    try:
        tabela = None
        if usar_cobre == "Sim":
            tabela = (st.session_state.get("cobre_resultado") or {}).get("aberturas_treino")
            if tabela is None:
                raise ValueError("Carregue na aba COBRE as aberturas físicas de treinamento da mesma rodada.")
        with st.spinner("Treinando a política e simulando o 1dtoy..."):
            st.session_state["ufjf_resultado"] = executar_pdde(
                pasta_caso(),
                n_iter=int(n_iter),
                n_forward=int(n_forward),
                n_sim=int(n_sim),
                seed=int(seed),
                aberturas_cobre=tabela,
            )
    except Exception as erro:
        st.session_state.pop("ufjf_resultado", None)
        st.error(f"Não foi possível executar a PDDE UFJF: {erro}")

if executar_oficial:
    try:
        with st.spinner("Executando o COBRE oficial..."):
            st.session_state["cobre_resultado"] = rodar_cobre(
                int(n_iter), int(n_forward), int(n_sim), int(seed), None
            )
    except subprocess.TimeoutExpired:
        st.session_state.pop("cobre_resultado", None)
        st.error("O COBRE excedeu o tempo limite desta execução.")
    except Exception as erro:
        st.session_state.pop("cobre_resultado", None)
        st.error(f"Não foi possível executar o COBRE: {erro}")

aba_ufjf, aba_cobre, aba_comp = st.tabs(
    ["1dtoy | PDDE UFJF", "1dtoy | PDDE COBRE", "Comparação"]
)

with aba_ufjf:
    st.subheader("PDDE UFJF")
    st.caption("Aberturas fixas no treinamento, forward amostrado e cortes no backward.")
    ufjf = st.session_state.get("ufjf_resultado")

    if erro_ufjf is not None:
        st.error(f"Não foi possível carregar o modelo.py ou os dados do 1dtoy: {erro_ufjf}")
    elif ufjf is None:
        st.info("Clique em Executar PDDE UFJF na barra lateral.")
    else:
        a, b, c, d = st.columns(4)
        a.metric("Treinamento (s)", formatar(ufjf["tempo_treino_s"]))
        b.metric("Simulação (s)", formatar(ufjf["tempo_simulacao_s"]))
        c.metric("Trajetórias no treino", ufjf["n_trajetorias_treino"])
        d.metric("Simulações finais", ufjf["n_sim"])

        conv = ufjf["convergencia"].rename(columns={
            "limite_inferior": "Limite inferior",
            "custo_forward_medio": "Custo médio forward",
        })
        grafico(px.line(
            conv, x="iteracao", y=["Limite inferior", "Custo médio forward"],
            title="Evolução do treinamento",
            labels={"iteracao": "Iteração", "value": "Custo descontado"},
            color_discrete_sequence=CORES,
        ))
        st.caption("O custo médio forward é amostral, não um limite superior exato.")

        dados = ufjf["simulacao"]
        fontes = {
            "geracao_hidro_mw": "UHE",
            "ute1_mw": "UTE 1",
            "ute2_mw": "UTE 2",
            "deficit_mw": "Déficit",
        }
        medias = dados.groupby("data", as_index=False)[
            ["volume_final_hm3", *fontes]
        ].mean()

        esquerda, direita = st.columns(2)
        with esquerda:
            grafico(px.line(
                medias, x="data", y="volume_final_hm3", markers=True,
                title="Volume final médio por estágio",
                labels={"data": "Estágio", "volume_final_hm3": "Volume (hm³)"},
                color_discrete_sequence=CORES,
            ))
        with direita:
            grafico(px.bar(
                medias.rename(columns=fontes), x="data", y=list(fontes.values()),
                title="Despacho médio e déficit", barmode="stack",
                labels={"data": "Estágio", "value": "Potência (MW)"},
                color_discrete_sequence=CORES,
            ))

        st.caption(f"Origem das aberturas: {ufjf['origem_aberturas']}.")
        with st.expander("Aberturas de treinamento"):
            st.dataframe(ufjf["aberturas"], hide_index=True, use_container_width=True)
            st.write("Trajetórias forward sorteadas")
            st.dataframe(ufjf["trajetorias_forward"], hide_index=True, use_container_width=True)
        with st.expander("Resultados médios por estágio"):
            st.dataframe(medias.round(3), hide_index=True, use_container_width=True)

        st.download_button(
            "Baixar simulações UFJF em CSV",
            data=dados.to_csv(index=False).encode("utf-8-sig"),
            file_name="1dtoy_simulacoes_ufjf.csv",
            mime="text/csv",
        )

with aba_cobre:
    st.subheader("Resultados do COBRE")
    st.caption(
        "Use arquivos da mesma rodada. A importação não depende do executável COBRE."
    )

    with st.expander("Importar resultados de uma execução", expanded=True):
        with st.form("importar_cobre"):
            arq_t = st.file_uploader(
                "training/metadata.json", type=["json"], key="meta_treino"
            )
            arq_s = st.file_uploader(
                "simulation/metadata.json", type=["json"], key="meta_sim"
            )
            arq_c = st.file_uploader(
                "Opcional: training/convergence.parquet",
                type=["parquet"], key="convergencia_cobre",
            )
            arq_r = st.file_uploader(
                "Opcional: simulation/scenario_summary.parquet",
                type=["parquet"], key="resumo_cenarios",
            )
            arq_a = st.file_uploader("Aberturas físicas de treinamento (opcional)", type=["csv", "parquet"],
                                     help="Para o modo Sim: estagio, abertura, afluencia_m3s, carga_mw.")
            importar = st.form_submit_button("Carregar resultados do COBRE")

        if importar:
            try:
                if arq_t is None or arq_s is None:
                    raise ValueError(
                        "Selecione os dois metadata.json, um da pasta training "
                        "e outro da pasta simulation."
                    )
                resultado = importar_cobre(
                    arq_t.getvalue(),
                    arq_s.getvalue(),
                    arq_c.getvalue() if arq_c is not None else None,
                    arq_r.getvalue() if arq_r is not None else None,
                    "Arquivos importados de uma execução externa",
                )
                if arq_a is not None:
                    if erro_ufjf is not None:
                        raise ValueError(f"Não foi possível validar contra o 1dtoy: {erro_ufjf}")
                    buffer = io.BytesIO(arq_a.getvalue())
                    dados = pd.read_parquet(buffer) if arq_a.name.lower().endswith(".parquet") else pd.read_csv(buffer)
                    resultado["aberturas_treino"] = validar_aberturas_cobre(dados, caso["etapas"])
                    resultado["arquivo_aberturas"] = arq_a.name
                st.session_state["cobre_resultado"] = resultado
                st.success("Resultados do COBRE carregados.")
            except Exception as erro:
                st.session_state.pop("cobre_resultado", None)
                st.error(f"Não foi possível importar os resultados: {erro}")

    cobre = st.session_state.get("cobre_resultado")
    if cobre is not None:
        st.caption(f"{cobre['origem']} | Versão: {cobre['versao'] or 'não informada'}")
        if cobre["software"]:
            st.caption(f"Software informado no arquivo: {cobre['software']}.")
        for aviso in cobre["avisos"]:
            st.warning(aviso)
        if cobre["n_sim_falhas"]:
            st.warning(f"Simulações com falha: {cobre['n_sim_falhas']}.")

        a, b, c, d = st.columns(4)
        a.metric("Treinamento (s)", formatar(cobre["tempo_treino_s"]))
        b.metric("Simulação (s)", formatar(cobre["tempo_simulacao_s"]))
        c.metric("Iterações registradas", formatar(cobre["n_iter"]))
        d.metric("Simulações registradas", formatar(cobre["n_sim"]))
        if cobre["fonte_sim"]:
            st.caption(f"Fonte da contagem de simulações: {cobre['fonte_sim']}.")

        conv = cobre["convergencia"]
        if not conv.empty:
            grafico(px.line(
                conv.sort_values("iteration"), x="iteration", y="lower_bound",
                title="Limite inferior do COBRE por iteração",
                labels={"iteration": "Iteração", "lower_bound": "Limite inferior"},
                color_discrete_sequence=CORES,
            ))

        custos = cobre["custos"]
        if not custos.empty:
            grafico(px.scatter(
                custos, x="scenario_id", y="discounted_immediate_cost",
                title="Custo descontado por cenário",
                labels={
                    "scenario_id": "Cenário",
                    "discounted_immediate_cost": "Custo descontado (USD)",
                },
                color_discrete_sequence=CORES,
            ))

with aba_comp:
    st.subheader("Comparação das últimas execuções")
    ufjf = st.session_state.get("ufjf_resultado")
    cobre = st.session_state.get("cobre_resultado")

    if ufjf is None or cobre is None:
        st.info("Execute a PDDE UFJF e carregue os resultados do COBRE.")
    else:
        linhas = []
        for rotulo, chave in [
            ("Treinamento (s)", "tempo_treino_s"),
            ("Simulação (s)", "tempo_simulacao_s"),
            ("Iterações registradas", "n_iter"),
            ("Trajetórias forward por iteração", "n_forward"),
            ("Trajetórias no treinamento", "n_trajetorias_treino"),
            ("Simulações finais registradas", "n_sim"),
            ("PLs resolvidos no treinamento", "n_pl_treino"),
        ]:
            u = ufjf.get(chave)
            c = cobre.get(chave)
            diff = c - u if c is not None and u is not None else None
            linhas.append({
                "Indicador": rotulo,
                "PDDE UFJF": formatar(u),
                "COBRE": formatar(c),
                "Diferença (COBRE menos UFJF)": formatar(diff),
            })

        st.dataframe(pd.DataFrame(linhas), hide_index=True, use_container_width=True)
        st.caption(f"Origem do resultado COBRE: {cobre['origem']}.")
        if cobre["status_treino"] == "partial" or cobre["status_sim"] in {
            "partial", "error", "failed"
        }:
            st.warning("A rodada do COBRE não está completa. Leia as diferenças com cautela.")

    st.markdown(
        """
        **PDDE UFJF:** rotina didática do PySDDP adaptada ao 1dtoy, com aberturas
        fixas no treinamento e cortes de custo futuro no backward.

        **COBRE:** usa os resultados da execução real. A mesma semente não
        garante que os dois programas usem as mesmas trajetórias.

        **Diferença de tempo:** valores de ambientes, configurações ou amostras
        diferentes são descritivos. A diferença não comprova ganho de desempenho.
        Um tempo ausente não é tratado como zero.
        """
    )

# Cole este bloco inteiro no final do app.py existente. Nao apague o codigo anterior.

"""Visualizacao do 1dtoy: uma UHE, uma barra e um patamar por estagio."""
from io import BytesIO
from pathlib import PurePosixPath
from zipfile import ZipFile

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

CHAVE = ['scenario_id', 'stage_id']
CAMPOS = {'hydros': {'storage_final_hm3':'volume_final_hm3', 'generation_mw':'geracao_hidro_mw',
                     'turbined_m3s':'turbinamento_m3s', 'spillage_m3s':'vertimento_m3s'},
          'thermals': {'generation_mw':'geracao_termica_mw'},
          'buses': {'load_mw':'carga_mw', 'deficit_mw':'deficit_mw'}}
CORES = {'PDDE UFJF':'#136589', 'COBRE':'#ad490c'}


def _numerico(df, campos, rotulo):
    faltam = set(campos) - set(df)
    if faltam:
        raise ValueError(f'{rotulo}: faltam {", ".join(sorted(faltam))}.')
    dados = df[list(campos)].apply(pd.to_numeric, errors='raise')
    if dados.empty or not np.isfinite(dados.to_numpy(dtype=float)).all():
        raise ValueError(f'{rotulo}: tabela vazia ou valores ausentes/nÃ£o finitos.')
    return dados


def convergencia(df, cobre=False):
    if not isinstance(df, pd.DataFrame) or df.empty:
        return pd.DataFrame()
    mapa = {'iteration':'iteracao','lower_bound':'limite_inferior','upper_bound':'custo_forward_medio'}
    dados = df.rename(columns={k:v for k,v in mapa.items() if v not in df})
    col = ['iteracao'] + [k for k in ('limite_inferior','custo_forward_medio') if k in dados]
    if len(col) < 2:
        raise ValueError('ConvergÃªncia: nenhuma coluna de Zinf ou Zsup encontrada.')
    # O COBRE pode deixar uma avaliaÃ§Ã£o de Zsup em branco em certas iteraÃ§Ãµes.
    dados = dados[col].apply(pd.to_numeric, errors='raise')
    if dados.iteracao.isna().any() or (dados.iteracao % 1 != 0).any() or dados.iteracao.duplicated().any():
        raise ValueError('ConvergÃªncia: iteraÃ§Ãµes invÃ¡lidas ou duplicadas.')
    if np.isinf(dados.to_numpy(dtype=float)).any():
        raise ValueError('ConvergÃªncia: valores infinitos.')
    if cobre and 'upper_bound_kind' in df:
        dados['tipo_zsup'] = df['upper_bound_kind'].astype('string').fillna('nÃ£o informado')
    return dados.sort_values('iteracao')


def operacional(df, tipo):
    if tipo == 'hydros':
        aliases = {'turbined_flow_m3s':'turbined_m3s', 'spillage_flow_m3s':'spillage_m3s', 'spilled_m3s':'spillage_m3s'}
        for de, para in aliases.items():
            if para not in df and de in df:
                df = df.rename(columns={de:para})
    mapa = CAMPOS[tipo]
    entidade = {'hydros':'hydro_id','thermals':'thermal_id','buses':'bus_id'}[tipo]
    presentes = [k for k in mapa if k in df]
    essenciais = {'hydros': {'storage_final_hm3','generation_mw'}, 'thermals': {'generation_mw'},
                  'buses': {'load_mw','deficit_mw'}}[tipo]
    if not essenciais.issubset(presentes):
        raise ValueError(f'{tipo}: faltam {", ".join(sorted(essenciais-set(presentes)))}.')
    extras = ['block_id'] if 'block_id' in df else []
    dados = _numerico(df, CHAVE+[entidade]+extras+presentes, tipo)
    for k in CHAVE+[entidade]+extras:
        if (dados[k] % 1 != 0).any():
            raise ValueError(f'{tipo}: identificador invÃ¡lido em {k}.')
    if dados.duplicated(CHAVE+[entidade]).any() or (extras and dados.groupby(CHAVE).block_id.nunique().gt(1).any()):
        raise ValueError(f'{tipo}: duplicatas ou mais de um patamar por cenÃ¡rio/estÃ¡gio.')
    n = dados[entidade].nunique()
    if n != {'hydros':1,'buses':1,'thermals':2}[tipo] or not dados.groupby(CHAVE).size().eq(n).all():
        raise ValueError(f'{tipo}: registros incompletos ou configuraÃ§Ã£o diferente do 1dtoy.')
    return dados.groupby(CHAVE, as_index=False)[presentes].sum().rename(columns=mapa)


def _ler_zip(conteudo):
    resultado, avisos = {}, []
    with ZipFile(BytesIO(conteudo)) as z:
        grupos = {k: [] for k in ['convergencia','pesos',*CAMPOS]}
        raizes = set()
        for item in z.infolist():
            p = PurePosixPath(item.filename)
            if item.is_dir() or '__MACOSX' in p.parts or p.suffix.lower() != '.parquet':
                continue
            partes = p.parts
            if partes[-2:] == ('training','convergence.parquet'):
                grupos['convergencia'].append(item); raizes.add(partes[:-2]); continue
            if partes[-2:] == ('simulation','scenario_summary.parquet'):
                grupos['pesos'].append(item); raizes.add(partes[:-2]); continue
            for i, segmento in enumerate(partes[:-2]):
                if segmento == 'simulation' and partes[i+1] in CAMPOS:
                    grupos[partes[i+1]].append(item); raizes.add(partes[:i]); break
        if len(raizes) != 1:
            raise ValueError('Selecione um ZIP com training/ e/ou simulation/ de uma Ãºnica rodada.')
        selecionados = [a for arquivos in grupos.values() for a in arquivos]
        if sum(a.file_size for a in selecionados) > 256*1024**2 or len(selecionados)>15000:
            raise ValueError('ZIP muito grande para este painel do 1dtoy.')
        for tipo, arquivos in grupos.items():
            if not arquivos:
                continue
            try:
                if len({a.filename for a in arquivos}) != len(arquivos):
                    raise ValueError('Caminhos duplicados no ZIP.')
                def ler(a):
                    bruto = pd.read_parquet(BytesIO(z.read(a)), engine='pyarrow')
                    if tipo in CAMPOS:
                        part = next((p for p in PurePosixPath(a.filename).parts if p.startswith('scenario_id=')),None)
                        if part:
                            sid = int(part.split('=',1)[1])
                            if 'scenario_id' not in bruto:
                                bruto['scenario_id'] = sid
                            elif not bruto.scenario_id.eq(sid).all():
                                raise ValueError('ID do cenÃ¡rio nÃ£o corresponde Ã  pasta.')
                    return bruto
                if tipo in ('pesos','convergencia') and len(arquivos)!=1:
                    raise ValueError('HÃ¡ mais de uma tabela para a mesma rodada.')
                df = pd.concat([ler(a) for a in arquivos], ignore_index=True)
                if tipo == 'convergencia':
                    resultado[tipo] = convergencia(df, cobre=True)
                elif tipo == 'pesos':
                    pesos = df.set_index('scenario_id')['probability'] if 'probability' in df else None
                    if pesos is not None and pesos.notna().any():
                        pesos = pd.to_numeric(pesos, errors='raise')
                        if not pesos.index.is_unique or not np.isfinite(pesos).all() or pesos.lt(0).any() or not np.isclose(pesos.sum(),1):
                            raise ValueError('Pesos de cenÃ¡rio invÃ¡lidos.')
                        resultado[tipo] = pesos
                else:
                    resultado[tipo] = operacional(df,tipo)
            except Exception as erro:
                avisos.append(f'{tipo}: {erro}')
    return resultado, avisos


ler_zip = st.cache_data(show_spinner=False, max_entries=3)(_ler_zip)


def _fig(titulo,x,y):
    return go.Figure().update_layout(title=titulo, xaxis_title=x, yaxis_title=y,
        template='plotly_white', paper_bgcolor='white', plot_bgcolor='white', font_color='black',
        separators=',.', hovermode='x unified', legend=dict(orientation='h', y=-0.23),
        margin=dict(l=25,r=25,t=60,b=80))


def _plot(fig,key):
    if fig.data:
        st.plotly_chart(fig, theme=None, use_container_width=True, key='1dtoy_graf_'+key)


def _agregar(d, campos, pesos=None, quantil=False):
    if d.empty:
        return pd.DataFrame()
    if d.duplicated(CHAVE).any():
        raise ValueError('Mais de uma linha por cenÃ¡rio/estÃ¡gio apÃ³s agregaÃ§Ã£o.')
    if not d.groupby('scenario_id').stage_id.nunique().eq(d.stage_id.nunique()).all():
        raise ValueError('HÃ¡ cenÃ¡rios sem todos os estÃ¡gios desta tabela.')
    d = d.copy()
    d['_p'] = 1.0 if pesos is None else d.scenario_id.map(pesos)
    if d._p.isna().any() or (pesos is not None and set(d.scenario_id)!=set(pesos.index)):
        raise ValueError('Os pesos nÃ£o correspondem aos cenÃ¡rios da tabela.')
    linhas=[]
    for t,g in d.groupby('stage_id'):
        linha = {'stage_id':t}
        for k in campos:
            v = g[k].to_numpy(dtype=float); w = g._p.to_numpy(dtype=float)
            linha[k] = np.average(v,weights=w)
            if quantil:
                idx = np.argsort(v); p = np.cumsum(w[idx])/w.sum()
                for q in (.05,.95):
                    linha[f'p{int(q*100)}'] = v[idx][np.searchsorted(p,q)]
        linhas.append(linha)
    return pd.DataFrame(linhas)


def _ufjf(r):
    d = r.get('simulacao')
    if not isinstance(d,pd.DataFrame) or d.empty:
        return {}
    d = d.rename(columns={'simulacao':'scenario_id','estagio':'stage_id'}).copy()
    d['geracao_termica_mw'] = d['ute1_mw']+d['ute2_mw']
    return {tipo: d[CHAVE+[c for c in mapa.values() if c in d]] for tipo,mapa in CAMPOS.items()}


def mostrar(ufjf=None, cobre=None, etapas=()):
    ufjf, cobre = ufjf or {}, cobre or {}
    st.subheader('GrÃ¡ficos: PDDE UFJF Ã— COBRE')
    arq = st.file_uploader('Carregar saÃ­das do COBRE (ZIP da pasta output)', type='zip', key='zip_graficos_1dtoy',
        help='Comprima a pasta com training/ e simulation/. NÃ£o precisa extrair nem juntar os Parquets.')
    cb, avisos = {}, []
    if arq:
        try:
            cb, avisos = ler_zip(arq.getvalue())
        except Exception as erro:
            st.error(f'NÃ£o foi possÃ­vel ler o ZIP: {erro}')
    for mensagem in avisos:
        st.warning(mensagem)
    uc = convergencia(ufjf.get('convergencia'))
    cc = cb.get('convergencia')
    if cc is None and not arq:
        for k in ('convergencia','conv'):
            if isinstance(cobre.get(k),pd.DataFrame) and not cobre[k].empty:
                try:
                    cc = convergencia(cobre[k],cobre=True)
                    break
                except ValueError:
                    pass
    if uc.empty and (cc is None or cc.empty):
        st.info('Execute a PDDE UFJF ou envie o histÃ³rico de convergÃªncia do COBRE no ZIP.')
    for coluna,titulo in [('limite_inferior','Zinf por iteraÃ§Ã£o'),('custo_forward_medio','Zsup por iteraÃ§Ã£o')]:
        fig = _fig(titulo,'IteraÃ§Ã£o','Custo (milhÃµes de unidades monetÃ¡rias)')
        for nome,d in [('PDDE UFJF',uc),('COBRE',cc)]:
            if d is None or coluna not in d or not d[coluna].notna().any():
                continue
            rotulo = nome + (' Â· mÃ©dia forward' if nome=='PDDE UFJF' and coluna=='custo_forward_medio' else '')
            extra = dict(text=d['tipo_zsup'], hovertemplate='%{y:,.3f}<br>Tipo: %{text}') if coluna=='custo_forward_medio' and 'tipo_zsup' in d else {}
            fig.add_scatter(x=d.iteracao,y=d[coluna]/1e6,name=rotulo,mode='lines+markers',
                            line=dict(color=CORES[nome]),connectgaps=False,**extra)
        _plot(fig,coluna)
    if not uc.empty or (cc is not None and not cc.empty):
        st.caption('Na UFJF, Zsup Ã© a mÃ©dia amostral dos forwards, nÃ£o um limite superior exato. As curvas nÃ£o precisam coincidir iteraÃ§Ã£o a iteraÃ§Ã£o.')
    datas = {e['id']:str(e['data'])[:7] for e in etapas if e.get('data')}
    ud = _ufjf(ufjf)
    series = {'PDDE UFJF':ud,'COBRE':cb}
    grupos = [('hydros','volume_final_hm3','Volume final armazenado','hmÂ³'),
              ('hydros','turbinamento_m3s','Turbinamento mÃ©dio','mÂ³/s'),
              ('hydros','vertimento_m3s','Vertimento mÃ©dio','mÂ³/s'),
              ('buses','atendida','Carga atendida (carga menos dÃ©ficit)','MW mÃ©dios'),
              ('buses','deficit_mw','DÃ©ficit mÃ©dio','MW mÃ©dios'),
              ('buses','risco','FrequÃªncia de dÃ©ficit','% dos cenÃ¡rios ou peso de probabilidade')]
    figs={k:_fig(t,'EstÃ¡gio',u) for _,k,t,u in grupos}
    desp = []
    for nome,origem in series.items():
        if nome=='COBRE' and any(t in origem for t in CAMPOS) and 'pesos' not in origem:
            st.caption('COBRE: mÃ©dias simples quando nÃ£o hÃ¡ pesos no ZIP. Para censo com probabilidades, inclua simulation/scenario_summary.parquet.')
        if nome=='COBRE' and any(a.startswith('pesos:') for a in avisos):
            st.warning('Resultados operativos do COBRE nÃ£o exibidos: pesos de cenÃ¡rio invÃ¡lidos.')
            continue
        pesos = origem.get('pesos')
        h,t,b = [origem.get(k) for k in CAMPOS]
        if b is not None:
            b = b.assign(atendida=b.carga_mw-b.deficit_mw, risco=100*(b.deficit_mw>1e-6))
        try:
            for tipo,k,_,_ in grupos:
                d = h if tipo=='hydros' else b
                if d is None or k not in d:
                    continue
                v = _agregar(d,[k],pesos,k=='volume_final_hm3')
                x = [datas.get(i,str(i)) for i in v.stage_id]
                cor=CORES[nome]
                f=figs[k]
                if 'p5' in v:
                    f.add_scatter(x=x,y=v.p5,mode='lines',line_width=0,showlegend=False,hoverinfo='skip')
                    f.add_scatter(x=x,y=v.p95,mode='lines',line_width=0,fill='tonexty',opacity=.28,
                                  fillcolor='rgba(19,101,137,0.18)' if nome=='PDDE UFJF' else 'rgba(173,73,12,0.18)', name=f'{nome} Â· P5â€“P95',hoverinfo='skip')
                f.add_scatter(x=x,y=v[k],name=nome,mode='lines+markers',line_color=cor)
            if all(x is not None for x in (h,t,b)):
                if any(set(map(tuple,h[CHAVE].to_numpy()))!=set(map(tuple,d[CHAVE].to_numpy())) for d in (t,b)):
                    raise ValueError('As tabelas de UHE, UTE e barra nÃ£o cobrem os mesmos cenÃ¡rios e estÃ¡gios; despacho omitido.')
                d=h[CHAVE+['geracao_hidro_mw']].merge(t,on=CHAVE,validate='one_to_one').merge(b,on=CHAVE,validate='one_to_one')
                desp.append((nome,_agregar(d,['geracao_hidro_mw','geracao_termica_mw','deficit_mw','carga_mw'],pesos)))
        except ValueError as erro:
            st.warning(f'{nome}: {erro}')
    for k,f in figs.items():
        _plot(f,k)
    for nome,v in desp:
        f=_fig(f'Despacho mÃ©dio e carga Â· {nome}','EstÃ¡gio','MW mÃ©dios')
        x=[datas.get(i,str(i)) for i in v.stage_id]
        for k,label,cor in [('geracao_hidro_mw','GeraÃ§Ã£o hidrÃ¡ulica','#136589'),('geracao_termica_mw','GeraÃ§Ã£o tÃ©rmica','#a6630b'),('deficit_mw','DÃ©ficit','#9b3053')]:
            f.add_bar(x=x,y=v[k],name=label,marker_color=cor)
        f.add_scatter(x=x,y=v.carga_mw,name='Carga',mode='lines+markers',line_color='black')
        f.update_layout(barmode='group')
        _plot(f,'despacho'+nome)
    if arq and not any(k in cb for k in CAMPOS):
        st.info('Para sobrepor os resultados operativos, inclua simulation/hydros/, simulation/thermals/ e simulation/buses/.')
    if ud and any(k in cb for k in CAMPOS):
        st.caption('ComparaÃ§Ã£o descritiva: cada curva usa a amostra de seu modelo. A sobreposiÃ§Ã£o nÃ£o torna as trajetÃ³rias pareadas.')


# INICIO_GRAFICOS_1DTOY

with aba_comp:
    mostrar(
        st.session_state.get("ufjf_resultado"),
        st.session_state.get("cobre_resultado"),
        (globals().get("caso") or {}).get("etapas", []),
    )
# FIM_GRAFICOS_1DTOY
