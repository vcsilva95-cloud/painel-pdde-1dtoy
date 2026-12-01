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
            raise ValueError('Selecione um ZIP com training/ e/ou simulation/ de uma única rodada.')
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
                                raise ValueError('ID do cenário não corresponde à pasta.')
                    return bruto
                if tipo in ('pesos','convergencia') and len(arquivos)!=1:
                    raise ValueError('Há mais de uma tabela para a mesma rodada.')
                df = pd.concat([ler(a) for a in arquivos], ignore_index=True)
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
    arq = st.file_uploader('Carregar saídas do COBRE (ZIP da pasta output)', type='zip', key='zip_graficos_1dtoy',
        help='Comprima a pasta com training/ e simulation/. Não precisa extrair nem juntar os Parquets.')
    cb, avisos = {}, []
    if arq:
        try:
            cb, avisos = ler_zip(arq.getvalue())
        except Exception as erro:
            st.error(f'Não foi possível ler o ZIP: {erro}')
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
        st.info('Execute a PDDE UFJF ou envie o histórico de convergência do COBRE no ZIP.')
    for coluna,titulo in [('limite_inferior','Zinf por iteração'),('custo_forward_medio','Zsup por iteração')]:
        fig = _fig(titulo,'Iteração','Custo (milhões de unidades monetárias)')
        for nome,d in [('PDDE UFJF',uc),('COBRE',cc)]:
            if d is None or coluna not in d or not d[coluna].notna().any():
                continue
            rotulo = nome + (' · média forward' if nome=='PDDE UFJF' and coluna=='custo_forward_medio' else '')
            extra = dict(text=d['tipo_zsup'], hovertemplate='%{y:,.3f}<br>Tipo: %{text}') if coluna=='custo_forward_medio' and 'tipo_zsup' in d else {}
            fig.add_scatter(x=d.iteracao,y=d[coluna]/1e6,name=rotulo,mode='lines+markers',
                            line=dict(color=CORES[nome]),connectgaps=False,**extra)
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
            st.caption('COBRE: médias simples quando não há pesos no ZIP. Para censo com probabilidades, inclua simulation/scenario_summary.parquet.')
        if nome=='COBRE' and any(a.startswith('pesos:') for a in avisos):
            st.warning('Resultados operativos do COBRE não exibidos: pesos de cenário inválidos.')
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
    if arq and not any(k in cb for k in CAMPOS):
        st.info('Para sobrepor os resultados operativos, inclua simulation/hydros/, simulation/thermals/ e simulation/buses/.')
    if ud and any(k in cb for k in CAMPOS):
        st.caption('Comparação descritiva: cada curva usa a amostra de seu modelo. A sobreposição não torna as trajetórias pareadas.')
