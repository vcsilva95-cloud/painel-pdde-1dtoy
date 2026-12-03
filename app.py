import json
import math
from pathlib import Path, PurePosixPath
from zipfile import ZipFile
from io import BytesIO
import numpy as np
import plotly.graph_objects as go

import pandas as pd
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
CORES = ["#1662a5", "#c65f20", "#358353", "#a54277"]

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
    st.plotly_chart(fig, theme=None, width="stretch")


def ler_parquet(opcional, nome, colunas, avisos):
    if opcional is None:
        return pd.DataFrame()
    try:
        dados = pd.read_parquet(BytesIO(opcional), engine="pyarrow")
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
        if not n_iter_parquet:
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
        avisos.append("Sem resumo da simulação em simulation/metadata.json ou scenario_summary.parquet.")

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
    treino = ler_json(treino_bytes, "training/metadata.json") if treino_bytes is not None else {}
    simulacao = ler_json(sim_bytes, "simulation/metadata.json") if sim_bytes is not None else {}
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


CHAVE = ['scenario_id', 'stage_id']
CAMPOS = {'hydros': {'storage_final_hm3':'volume_final_hm3', 'generation_mw':'geracao_hidro_mw',
                     'turbined_m3s':'turbinamento_m3s', 'spillage_m3s':'vertimento_m3s'},
          'thermals': {'generation_mw':'geracao_termica_mw'},
          'buses': {'load_mw':'carga_mw', 'deficit_mw':'deficit_mw'}}
CORES_COMPARACAO = {'PDDE UFJF':'#136589', 'COBRE':'#ad490c'}


def _numerico(df, campos, rotulo):
    faltam = set(campos) - set(df)
    if faltam:
        raise ValueError(f'{rotulo}: faltam {", ".join(sorted(faltam))}.')
    dados = df[list(campos)].apply(pd.to_numeric, errors='raise')
    if dados.empty or not np.isfinite(dados.to_numpy(dtype=float)).all():
        raise ValueError(f'{rotulo}: tabela vazia ou valores ausentes/não finitos.')
    return dados


def convergencia(df, cobre=False):
    if not isinstance(df, pd.DataFrame) or df.empty:
        return pd.DataFrame()
    mapa = {'iteration':'iteracao','lower_bound':'limite_inferior','upper_bound':'custo_forward_medio'}
    dados = df.rename(columns={k:v for k,v in mapa.items() if v not in df})
    col = ['iteracao'] + [k for k in ('limite_inferior','custo_forward_medio') if k in dados]
    if len(col) < 2:
        raise ValueError('Convergência: nenhuma coluna de Zinf ou Zsup encontrada.')
    # O COBRE pode deixar uma avaliação de Zsup em branco em certas iterações.
    dados = dados[col].apply(pd.to_numeric, errors='raise')
    if dados.iteracao.isna().any() or (dados.iteracao % 1 != 0).any() or dados.iteracao.duplicated().any():
        raise ValueError('Convergência: iterações inválidas ou duplicadas.')
    if np.isinf(dados.to_numpy(dtype=float)).any():
        raise ValueError('Convergência: valores infinitos.')
    if cobre and 'upper_bound_kind' in df:
        dados['tipo_zsup'] = df['upper_bound_kind'].astype('string').fillna('não informado')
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
            raise ValueError(f'{tipo}: identificador inválido em {k}.')
    if dados.duplicated(CHAVE+[entidade]).any() or (extras and dados.groupby(CHAVE).block_id.nunique().gt(1).any()):
        raise ValueError(f'{tipo}: duplicatas ou mais de um patamar por cenário/estágio.')
    n = dados[entidade].nunique()
    if n != {'hydros':1,'buses':1,'thermals':2}[tipo] or not dados.groupby(CHAVE).size().eq(n).all():
        raise ValueError(f'{tipo}: registros incompletos ou configuração diferente do 1dtoy.')
    return dados.groupby(CHAVE, as_index=False)[presentes].sum().rename(columns=mapa)


def _operacao_cobre(nomes, ler):
    resultado, avisos = {}, []
    grupos = {k: [] for k in ['pesos', *CAMPOS]}
    for nome in nomes:
        p = PurePosixPath(nome)
        partes = p.parts
        if nome == 'simulation/scenario_summary.parquet':
            grupos['pesos'].append(nome)
        elif (len(partes) >= 3 and partes[0] == 'simulation' and
              partes[1] in CAMPOS and p.suffix.lower() == '.parquet'):
            grupos[partes[1]].append(nome)
    for tipo, arquivos in grupos.items():
        if not arquivos:
            continue
        try:
            if len({a for a in arquivos}) != len(arquivos):
                raise ValueError('Caminhos duplicados no ZIP.')
            def ler_tabela(a):
                bruto = pd.read_parquet(BytesIO(ler(a)), engine='pyarrow')
                if tipo in CAMPOS:
                    part = next((p for p in PurePosixPath(a).parts if p.startswith('scenario_id=')),None)
                    if part:
                        sid = int(part.split('=',1)[1])
                        if 'scenario_id' not in bruto:
                            bruto['scenario_id'] = sid
                        elif not bruto.scenario_id.eq(sid).all():
                            raise ValueError('ID do cenário não corresponde à pasta.')
                return bruto
            if tipo in ('pesos','convergencia') and len(arquivos)!=1:
                raise ValueError('Há mais de uma tabela para a mesma rodada.')
            df = pd.concat([ler_tabela(a) for a in arquivos], ignore_index=True)
            if tipo == 'convergencia':
                resultado[tipo] = convergencia(df, cobre=True)
            elif tipo == 'pesos':
                pesos = df.set_index('scenario_id')['probability'] if 'probability' in df else None
                if pesos is not None and pesos.notna().any():
                    pesos = pd.to_numeric(pesos, errors='raise')
                    if not pesos.index.is_unique or not np.isfinite(pesos).all() or pesos.lt(0).any() or not np.isclose(pesos.sum(),1):
                        raise ValueError('Pesos de cenário inválidos.')
                    resultado[tipo] = pesos
            else:
                resultado[tipo] = operacional(df,tipo)
        except Exception as erro:
            avisos.append(f'{tipo}: {erro}')
    return resultado, avisos

def _fig(titulo,x,y):
    return go.Figure().update_layout(title=titulo, xaxis_title=x, yaxis_title=y,
        template='plotly_white', paper_bgcolor='white', plot_bgcolor='white', font_color='black',
        separators=',.', hovermode='x unified', legend=dict(orientation='h', y=-0.23),
        margin=dict(l=25,r=25,t=60,b=80))


def _plot(fig,key):
    if fig.data:
        st.plotly_chart(fig, theme=None, width="stretch", key='1dtoy_graf_'+key)


def _agregar(d, campos, pesos=None, quantil=False):
    if d.empty:
        return pd.DataFrame()
    if d.duplicated(CHAVE).any():
        raise ValueError('Mais de uma linha por cenário/estágio após agregação.')
    if not d.groupby('scenario_id').stage_id.nunique().eq(d.stage_id.nunique()).all():
        raise ValueError('Há cenários sem todos os estágios desta tabela.')
    d = d.copy()
    d['_p'] = 1.0 if pesos is None else d.scenario_id.map(pesos)
    if d._p.isna().any() or (pesos is not None and set(d.scenario_id)!=set(pesos.index)):
        raise ValueError('Os pesos não correspondem aos cenários da tabela.')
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
    st.subheader('Gráficos: PDDE UFJF × COBRE')
    cb = cobre.get('operacao', {})
    avisos = cobre.get('avisos', [])
    uc = convergencia(ufjf.get('convergencia'))
    try:
        cc = convergencia(cobre.get('convergencia'), cobre=True)
    except ValueError as erro:
        st.warning(f'Convergência do COBRE: {erro}')
        cc = pd.DataFrame()
    if uc.empty and (cc is None or cc.empty):
        st.info('Execute a PDDE UFJF ou confira a saída fixa do COBRE no repositório.')
    for coluna,titulo in [('limite_inferior','Zinf por iteração'),('custo_forward_medio','Zsup por iteração')]:
        fig = _fig(titulo,'Iteração','Custo (milhões de unidades monetárias)')
        for nome,d in [('PDDE UFJF',uc),('COBRE',cc)]:
            if d is None or coluna not in d or not d[coluna].notna().any():
                continue
            rotulo = nome + (' · média forward' if nome=='PDDE UFJF' and coluna=='custo_forward_medio' else '')
            extra = dict(text=d['tipo_zsup'], hovertemplate='%{y:,.3f}<br>Tipo: %{text}') if coluna=='custo_forward_medio' and 'tipo_zsup' in d else {}
            fig.add_scatter(x=d.iteracao,y=d[coluna]/1e6,name=rotulo,mode='lines+markers',
                            line=dict(color=CORES_COMPARACAO[nome]),connectgaps=False,**extra)
        _plot(fig,coluna)
    if not uc.empty or (cc is not None and not cc.empty):
        st.caption('Na UFJF, Zsup é a média amostral dos forwards, não um limite superior exato. As curvas não precisam coincidir iteração a iteração.')
    datas = {e['id']:str(e['data'])[:7] for e in etapas if e.get('data')}
    ud = _ufjf(ufjf)
    series = {'PDDE UFJF':ud,'COBRE':cb}
    grupos = [('hydros','volume_final_hm3','Volume final armazenado','hm³'),
              ('hydros','turbinamento_m3s','Turbinamento médio','m³/s'),
              ('hydros','vertimento_m3s','Vertimento médio','m³/s'),
              ('buses','atendida','Carga atendida (carga menos déficit)','MW médios'),
              ('buses','deficit_mw','Déficit médio','MW médios'),
              ('buses','risco','Frequência de déficit','% dos cenários ou peso de probabilidade')]
    figs={k:_fig(t,'Estágio',u) for _,k,t,u in grupos}
    desp = []
    for nome,origem in series.items():
        if nome=='COBRE' and any(t in origem for t in CAMPOS) and 'pesos' not in origem:
            st.caption('COBRE: médias simples quando não há pesos na saída importada. Para censo com probabilidades, inclua simulation/scenario_summary.parquet.')
        if nome=='COBRE' and any(a.startswith('pesos:') for a in avisos):
            st.warning('Resultados operativos do COBRE não exibidos: pesos de cenário inválidos.')
            continue
        pesos = origem.get('pesos')
        h,t,b = [origem.get(k) for k in CAMPOS]
        if b is not None and {"carga_mw", "deficit_mw"}.issubset(b):
            b = b.assign(atendida=b.carga_mw-b.deficit_mw, risco=100*(b.deficit_mw>1e-6))
        try:
            for tipo,k,_,_ in grupos:
                d = h if tipo=='hydros' else b
                if d is None or k not in d:
                    continue
                v = _agregar(d,[k],pesos,k=='volume_final_hm3')
                x = [datas.get(i,str(i)) for i in v.stage_id]
                cor=CORES_COMPARACAO[nome]
                f=figs[k]
                if 'p5' in v:
                    f.add_scatter(x=x,y=v.p5,mode='lines',line_width=0,showlegend=False,hoverinfo='skip')
                    f.add_scatter(x=x,y=v.p95,mode='lines',line_width=0,fill='tonexty',opacity=.28,
                                  fillcolor='rgba(19,101,137,0.18)' if nome=='PDDE UFJF' else 'rgba(173,73,12,0.18)', name=f'{nome} · P5–P95',hoverinfo='skip')
                f.add_scatter(x=x,y=v[k],name=nome,mode='lines+markers',line_color=cor)
            if all(x is not None for x in (h,t,b)):
                if any(set(map(tuple,h[CHAVE].to_numpy()))!=set(map(tuple,d[CHAVE].to_numpy())) for d in (t,b)):
                    raise ValueError('As tabelas de UHE, UTE e barra não cobrem os mesmos cenários e estágios; despacho omitido.')
                d=h[CHAVE+['geracao_hidro_mw']].merge(t,on=CHAVE,validate='one_to_one').merge(b,on=CHAVE,validate='one_to_one')
                desp.append((nome,_agregar(d,['geracao_hidro_mw','geracao_termica_mw','deficit_mw','carga_mw'],pesos)))
        except ValueError as erro:
            st.warning(f'{nome}: {erro}')
    for k,f in figs.items():
        _plot(f,k)
    for nome,v in desp:
        f=_fig(f'Despacho médio e carga · {nome}','Estágio','MW médios')
        x=[datas.get(i,str(i)) for i in v.stage_id]
        for k,label,cor in [('geracao_hidro_mw','Geração hidráulica','#136589'),('geracao_termica_mw','Geração térmica','#a6630b'),('deficit_mw','Déficit','#9b3053')]:
            f.add_bar(x=x,y=v[k],name=label,marker_color=cor)
        f.add_scatter(x=x,y=v.carga_mw,name='Carga',mode='lines+markers',line_color='black')
        f.update_layout(barmode='group')
        _plot(f,'despacho'+nome)
    if cobre and not any(k in cb for k in CAMPOS):
        st.info('Para sobrepor os resultados operativos, inclua simulation/hydros/, simulation/thermals/ e simulation/buses/.')
    if ud and any(k in cb for k in CAMPOS):
        st.caption('Comparação descritiva: cada curva usa a amostra de seu modelo. A sobreposição não torna as trajetórias pareadas.')




def carregar_output(entradas, ler, origem):
    """Importa uma rodada sem extrair arquivos nem misturar pastas."""
    indice, raizes = {}, set()
    for caminho, tamanho, chave in entradas:
        p = PurePosixPath(caminho.replace(chr(92), '/'))
        if p.is_absolute() or '..' in p.parts or '__MACOSX' in p.parts:
            continue
        for i, segmento in enumerate(p.parts[:-1]):
            if segmento not in {'training', 'simulation'}:
                continue
            relativo = '/'.join(p.parts[i:])
            if relativo not in ARQUIVOS_OUTPUT and not (
                segmento == 'simulation' and len(p.parts[i:]) >= 3
                and p.parts[i+1] in CAMPOS and p.suffix.lower() == '.parquet'
            ):
                continue
            if relativo in indice:
                raise ValueError(f'Caminho duplicado ou saídas de mais de uma rodada: {relativo}.')
            indice[relativo] = (tamanho, chave)
            raizes.add(p.parts[:i])
            break
    if len(raizes) != 1:
        raise ValueError('Não foi encontrada uma saída única do COBRE. Preserve as subpastas training e simulation da rodada original.')
    if len(indice) > 15000 or sum(t for t, _ in indice.values()) > 256 * 1024**2:
        raise ValueError('Os arquivos relevantes ultrapassam o limite de importação do painel.')

    def obter(nome):
        return ler(indice[nome][1]) if nome in indice else None

    resultado = importar_cobre(obter('training/metadata.json'), obter('simulation/metadata.json'),
                               obter('training/convergence.parquet'), obter('simulation/scenario_summary.parquet'), origem)
    resultado['operacao'], avisos = _operacao_cobre(indice, obter)
    resultado['avisos'].extend(avisos)
    return resultado


ARQUIVOS_OUTPUT = {
    "training/metadata.json", "training/convergence.parquet",
    "simulation/metadata.json", "simulation/scenario_summary.parquet",
}


@st.cache_data(show_spinner=False, max_entries=4)
def ler_cobre_fixo(caminho, assinatura, origem):
    """Somente leitura. A assinatura invalida o cache quando a saída muda."""
    pasta = Path(caminho)
    if pasta.is_file():
        with ZipFile(pasta) as z:
            entradas = ((i.filename, i.file_size, i) for i in z.infolist() if not i.is_dir())
            return carregar_output(entradas, z.read, origem)
    entradas = ((nome, tamanho, pasta / nome) for nome, tamanho, _ in assinatura)
    return carregar_output(entradas, Path.read_bytes, origem)


def localizar_cobre_fixo(raiz):
    """Prioriza a pasta output; aceita ZIP integral como alternativa."""
    pasta = raiz / "output"
    if pasta.is_dir():
        arquivos = []
        for p in pasta.rglob("*"):
            if p.is_file():
                dados = p.stat()
                arquivos.append((p.relative_to(pasta).as_posix(), dados.st_size, dados.st_mtime_ns))
        return ler_cobre_fixo(str(pasta), tuple(sorted(arquivos)), "Pasta output do repositório")
    for nome in ("output.zip", "cobre_output.zip"):
        arquivo = raiz / nome
        if arquivo.is_file():
            dados = arquivo.stat()
            return ler_cobre_fixo(str(arquivo), (dados.st_size, dados.st_mtime_ns),
                                 f"{nome} do repositório")
    return None


st.title("1dtoy | Comparação de PDDE")
st.caption("Despacho hidrotérmico com uma UHE, duas UTEs e uma barra.")

try:
    from modelo import carregar_1dtoy, executar_pdde

    caso = carregar_1dtoy(pasta_caso())
    erro_ufjf = None
except Exception as erro:
    caso = {}
    erro_ufjf = str(erro)

with st.sidebar:
    st.header("Parâmetros da PDDE UFJF")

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
        executar_ufjf = st.form_submit_button("Executar PDDE UFJF")

    st.caption("Os parâmetros alteram apenas a PDDE UFJF. O resultado do COBRE é fixo.")

if executar_ufjf and erro_ufjf is None:
    try:
        with st.spinner("Treinando a política e simulando o 1dtoy..."):
            st.session_state["ufjf_resultado"] = executar_pdde(
                pasta_caso(),
                n_iter=int(n_iter),
                n_forward=int(n_forward),
                n_sim=int(n_sim),
                seed=int(seed),
            )
    except Exception as erro:
        st.session_state.pop("ufjf_resultado", None)
        st.error(f"Não foi possível executar a PDDE UFJF: {erro}")

erro_cobre = None
try:
    with st.spinner("Lendo a rodada de referência do COBRE..."):
        cobre = localizar_cobre_fixo(RAIZ)
except Exception as erro:
    cobre = None
    erro_cobre = str(erro)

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

        conv = ufjf["convergencia"].sort_values("iteracao").rename(columns={
            "limite_inferior": "Zinf (limite inferior)",
            "custo_forward_medio": "Zsup (média forward)",
        })
        fig = go.Figure()
        for coluna, cor in zip(("Zinf (limite inferior)", "Zsup (média forward)"), CORES):
            fig.add_scatter(x=conv.iteracao.tolist(), y=conv[coluna].tolist(), name=coluna,
                            mode="lines+markers", line=dict(color=cor))
        fig.update_layout(title=f"Convergência da PDDE UFJF | {ufjf['n_iter']} iterações executadas",
                          xaxis_title="Iteração", yaxis_title="Custo descontado")
        fig.update_xaxes(tickformat="d", dtick=1 if len(conv) <= 15 else None)
        fig.update_layout(hovermode="x unified", separators=",.")
        grafico(fig)
        st.caption("Zsup é uma média amostral dos custos forward. A rotina executa o número configurado de iterações; a proximidade entre as curvas não comprova convergência.")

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
            fig_volume = _fig("Volume final médio por estágio", "Estágio", "Volume (hm³)")
            fig_volume.add_scatter(x=medias.data.tolist(), y=medias.volume_final_hm3.tolist(), mode="lines+markers", line_color=CORES[0])
            grafico(fig_volume)
        with direita:
            fig_despacho = go.Figure()
            for (campo, rotulo), cor in zip(fontes.items(), CORES):
                fig_despacho.add_bar(x=medias.data.tolist(), y=medias[campo].tolist(), name=rotulo, marker_color=cor)
            fig_despacho.update_layout(title="Despacho médio e déficit", barmode="stack",
                                       xaxis_title="Estágio", yaxis_title="Potência (MW)")
            grafico(fig_despacho)

        st.caption(f"Origem das aberturas: {ufjf['origem_aberturas']}.")
        with st.expander("Aberturas de treinamento"):
            st.dataframe(ufjf["aberturas"].rename(columns={"estagio": "Estágio", "abertura": "Abertura", "afluencia_m3s": "Afluência (m³/s)", "carga_mw": "Carga (MW)"}), hide_index=True, width="stretch")
            st.write("Trajetórias forward sorteadas")
            st.dataframe(ufjf["trajetorias_forward"].rename(columns={"iteracao": "Iteração", "trajetoria": "Trajetória", "estagio": "Estágio", "abertura": "Abertura"}), hide_index=True, width="stretch")
        with st.expander("Resultados médios por estágio"):
            st.dataframe(medias.rename(columns={"data": "Estágio", "volume_final_hm3": "Volume final (hm³)", **fontes}).round(3), hide_index=True, width="stretch")

        st.download_button(
            "Baixar simulações UFJF em CSV",
            data=dados.to_csv(index=False).encode("utf-8-sig"),
            file_name="1dtoy_simulacoes_ufjf.csv",
            mime="text/csv",
        )

with aba_cobre:
    st.subheader("Resultados do COBRE")
    st.caption("Rodada de referência fixa. O painel lê os resultados sem executar o COBRE.")
    if erro_cobre:
        st.error(f"Não foi possível ler a saída fixa do COBRE: {erro_cobre}")
    elif cobre is None:
        st.info("Inclua a pasta output ou o arquivo output.zip no repositório, ao lado de app.py.")
    else:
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
            hist = conv.sort_values("iteration")
            fig_cobre = _fig("Limite inferior do COBRE por iteração", "Iteração", "Limite inferior")
            fig_cobre.add_scatter(x=hist.iteration.tolist(), y=hist.lower_bound.tolist(), mode="lines", line_color=CORES[0])
            grafico(fig_cobre)
        custos = cobre["custos"]
        if not custos.empty:
            fig_custos = _fig("Custo descontado por cenário", "Cenário", "Custo descontado (USD)")
            fig_custos.add_scatter(x=custos.scenario_id.tolist(), y=custos.discounted_immediate_cost.tolist(), mode="markers", marker_color=CORES[0])
            grafico(fig_custos)


with aba_comp:
    st.subheader("PDDE UFJF × referência fixa do COBRE")
    ufjf = st.session_state.get("ufjf_resultado")

    if ufjf is None or cobre is None:
        st.info("Para comparar, execute a PDDE UFJF e confirme se a referência está disponível na aba COBRE.")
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

        st.dataframe(pd.DataFrame(linhas), hide_index=True, width="stretch")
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


with aba_comp:
    mostrar(st.session_state.get("ufjf_resultado"), cobre, caso.get("etapas", []))
