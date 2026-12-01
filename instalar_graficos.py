"""Acrescenta os graficos ao fim da aba Comparacao, sem mudar o modelo."""
from pathlib import Path

app = Path(__file__).with_name('app.py')
marcador = '# INICIO_GRAFICOS_1DTOY'
bloco = '''

# INICIO_GRAFICOS_1DTOY
from graficos_1dtoy import mostrar as mostrar_graficos_1dtoy

with aba_comp:
    mostrar_graficos_1dtoy(
        st.session_state.get("ufjf_resultado"),
        st.session_state.get("cobre_resultado"),
        caso.get("etapas", []),
    )
# FIM_GRAFICOS_1DTOY
'''
if not app.is_file():
    raise SystemExit('Copie os arquivos da atualização para a pasta onde está app.py.')
texto = app.read_text(encoding='utf-8-sig')
if marcador in texto:
    raise SystemExit('Os gráficos já estão instalados.')
if not all(k in texto for k in ('aba_comp','ufjf_resultado','cobre_resultado','caso =')):
    raise SystemExit('Este app.py não é a versão esperada do painel 1dtoy. Nenhum arquivo foi alterado.')
novo = texto.rstrip()+bloco
compile(novo,str(app),'exec')
backup = app.with_name('app.py.antes_dos_graficos')
if not backup.exists():
    backup.write_bytes(app.read_bytes())
app.write_text(novo,encoding='utf-8')
print('Gráficos instalados na aba Comparação. O arquivo modelo.py não foi alterado.')
