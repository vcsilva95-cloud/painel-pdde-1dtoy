"""Adapter for the installed PySDDP 0.0.64 Classroom.pdde (MIT).

Keep the package's forward/backward loops and cut construction. Inject only
sampling, the iteration budget and the stage problem for the 1dtoy case.
No mutation of the installed package or its random generator.
"""
from functools import lru_cache
from importlib.metadata import version
import inspect
from textwrap import dedent
from types import SimpleNamespace


@lru_cache(maxsize=1)
def _rotina():
    from PySDDP.PowerSystem import Classroom
    if version('PySDDP') != '0.0.64':
        raise RuntimeError('Instale PySDDP==0.0.64 conforme requirements.txt.')
    fonte = dedent(inspect.getsource(Classroom.pdde))
    def alterar(de, para):
        nonlocal fonte
        if fonte.count(de) != 1:
            raise RuntimeError('A rotina PDDE instalada difere da versao suportada.')
        fonte = fonte.replace(de, para, 1)
    alterar('def pdde(self, nr_est, nr_aberturas, nr_forwards, imprime):',
            'def pdde(self, nr_est, nr_aberturas, nr_forwards, imprime, n_iter):')
    a = fonte.index('    random.seed(30)')
    b = fonte.index('    Num_UHE', a)
    fonte = fonte[:a] + fonte[b:]
    alterar('    while not Convergiu:\n', '    while iteracao < n_iter:\n'
            '        SeqForward = self.sorteia_forward()\n')
    a = fonte.index('        if ZINF_MED[iteracao] >= LINF')
    b = fonte.index('        # Backward', a)
    fonte = fonte[:a] + fonte[b:]
    alterar('for iabt in range(nr_aberturas):', 'for iabt in range(self.quantidades[iest]):')
    alterar('MatrizAberturas[iest, iabt]', 'iabt')
    alterar('Corte_Medio["Termo_Indep"]/nr_aberturas',
            'Corte_Medio["Termo_Indep"]/self.quantidades[iest]')
    alterar('Corte_Medio["Coefs"][i]/nr_aberturas',
            'Corte_Medio["Coefs"][i]/self.quantidades[iest]')
    # Pass indexes (not only the water values) so each inflow stays paired
    # with its own load, even if two stochastic outcomes have equal inflow.
    trecho = 'resultado = self.despacho_pdde(VI, AFL, pote_de_corte, iest + 1, imprime)'
    for idx in ('SeqForward[iest,ifwd]', 'iabt'):
        assert trecho in fonte
        fonte = fonte.replace(trecho, f'resultado = self.despacho(VI, {idx}, pote_de_corte, iest)', 1)
    a = fonte.index('        iteracao = iteracao + 1')
    b = fonte.index('    return(', a)
    fonte = (fonte[:a] + '        ZINF_MED[iteracao] = self.limite_raiz(pote_de_corte)\n'
             '        iteracao += 1\n\n' + fonte[b:])
    contexto = dict(Classroom.pdde.__globals__)
    exec(compile(fonte, '<PySDDP Classroom.pdde: adaptacao 1dtoy>', 'exec'), contexto)
    return contexto['pdde']


def treinar(aberturas, volume, n_iter, n_forward, rng, resolver):
    import numpy as np
    quantidades = [len(e) for e in aberturas]
    caminhos = []
    chamadas = 0

    def forward():
        traj = np.vstack([rng.integers(q, size=n_forward) for q in quantidades])
        caminhos.append(traj.T.copy())
        return traj

    def despacho(VI, abertura, cortes, iest):
        nonlocal chamadas
        chamadas += 1
        r = resolver(iest, VI[0], aberturas[iest][abertura], cortes)
        return {'DGer': {'CustoTotal': r['objetivo'], 'CustoFuturo': r['custo_futuro_estimado']},
                'UHE': [{'vf': r['volume_final_hm3'], 'cma': -r['dual_volume']}]}

    def raiz(cortes):
        return float(np.mean([despacho([volume], j, cortes, 0)['DGer']['CustoTotal']
                              for j in range(quantidades[0])]))

    contexto = SimpleNamespace(quantidades=quantidades, sorteia_forward=forward,
                              despacho=despacho, limite_raiz=raiz,
                              sistema={'DGer': {'Nr_Cen': max(quantidades), 'Nr_Est': len(aberturas)},
                                       'UHE': [{'VI': volume, 'Afl': [[a for a, _ in e] for e in aberturas]}]})
    zinf, zsup, _, _, cortes = _rotina()(contexto, len(aberturas), max(quantidades),
                                        n_forward, False, n_iter)
    return zinf, zsup, cortes, chamadas, caminhos
