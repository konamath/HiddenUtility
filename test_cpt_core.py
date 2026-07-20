"""Testes unitários do núcleo CPT + GPD.

Os três testes que o paper exige explicitamente (§9 do contexto):
  * subcerteza: soma dos pesos != 1 (se der exatamente 1, é ponderação pontual);
  * dominância estocástica de primeira ordem;
  * ponto fixo de Prelec w_delta(e^{-1}) = e^{-1}.

Mais os invariantes que matam os bugs clássicos de direção na Eq. (3).
"""

import numpy as np
import pytest
from scipy.stats import genpareto

from cpt_core import (Theta, prelec, value, value_inv, decision_weights,
                      cpt_functional, certainty_equivalent, fit_gpd_tail,
                      semiparametric_quantiles, mean_excess, amplification)

TK92 = Theta(alpha=0.88, lam=2.25, delta=0.61)

GRID = [Theta(a, l, d)
        for a in (0.50, 0.88, 1.00)
        for l in (1.00, 2.25, 4.00)
        for d in (0.40, 0.61, 1.00)]


# ------------------------------------------------------------------- Prelec

@pytest.mark.parametrize("delta", [0.3, 0.4, 0.61, 0.8, 1.0, 1.5])
def test_prelec_ponto_fixo(delta):
    # Proposição 1: w_delta(e^{-1}) = e^{-1} para todo delta.
    assert prelec(np.exp(-1.0), delta) == pytest.approx(np.exp(-1.0), abs=1e-14)


def test_prelec_extremos():
    assert prelec(0.0, 0.61) == 0.0
    assert prelec(1.0, 0.61) == pytest.approx(1.0, abs=1e-15)


def test_prelec_identidade_em_delta_1():
    p = np.linspace(0.01, 0.99, 50)
    assert np.allclose(prelec(p, 1.0), p, atol=1e-14)


# ----------------------------------------------- pesos de decisão (Eq. 3)

def test_pesos_ouro_T4():
    # Amostra tipo [-2, -1, 1, 3] com r0 = 0: T = 4, m = 2.
    # Pesos montados à mão, direto da Eq. (3), com delta+ != delta- para
    # pinar também QUAL ponderação entra em cada bloco.
    th = Theta(alpha=0.88, lam=2.25, delta=0.61, delta_minus=0.69)
    pi = decision_weights(T=4, m=2, theta=th)
    wp = lambda p: prelec(p, 0.61)   # ganhos
    wm = lambda p: prelec(p, 0.69)   # perdas
    esperado = np.array([
        wm(1 / 4),                # pi_1 = w-(1/4) - w-(0)      (cumulativa, de baixo)
        wm(2 / 4) - wm(1 / 4),    # pi_2
        wp(2 / 4) - wp(1 / 4),    # pi_3 = w+((4-3+1)/4) - w+((4-3)/4)  (decumulativa)
        wp(1 / 4),                # pi_4 = w+(1/4) - w+(0)
    ])
    assert np.allclose(pi, esperado, atol=1e-15)


def test_extremos_superponderados():
    # O invariante que mata o bug de direção: pi_T deve ser EXATAMENTE w+(1/T).
    # A acumulação de ganhos "de baixo" (erro clássico) daria
    # 1 - w+((T-1)/T) ~ 0.85% em vez de 3.0% para T = 2500, delta = 0.61.
    T, th = 2500, TK92
    pi = decision_weights(T, m=T // 2, theta=th)
    assert pi[0] == pytest.approx(prelec(1 / T, th.dminus), abs=1e-15)
    assert pi[-1] == pytest.approx(prelec(1 / T, th.delta), abs=1e-15)
    assert pi[-1] > 10 / T          # superponderação da melhor obs. (aqui ~75x)
    assert pi[0] > 10 / T           # e da pior


def test_subcerteza_telescopagem():
    # Proposição 2: soma = w-(m/T) + w+(1 - m/T). Para delta < 1 e m/T ~ 1/2,
    # a soma fica ~0.90 — bem longe de 1. Soma exatamente 1 => ponderação
    # pontual => o paper inteiro está errado.
    T, m, th = 1000, 487, TK92
    pi = decision_weights(T, m, th)
    fechado = prelec(m / T, th.dminus) + prelec(1.0 - m / T, th.delta)
    assert np.sum(pi) == pytest.approx(fechado, abs=1e-12)
    assert abs(np.sum(pi) - 1.0) > 0.05
    assert np.all(pi > 0.0)


def test_delta_1_recupera_pesos_uniformes():
    # Em delta = 1 a Prelec é a identidade: pi_i = 1/T e a soma volta a ser 1.
    pi = decision_weights(100, 37, Theta(0.88, 2.25, 1.0))
    assert np.allclose(pi, 1 / 100, atol=1e-14)
    assert np.sum(pi) == pytest.approx(1.0, abs=1e-12)


def test_casos_degenerados_m():
    # m = 0 (nenhuma perda) e m = T (só perdas) não podem quebrar.
    for m in (0, 50):
        pi = decision_weights(50, m, TK92)
        assert pi.shape == (50,) and np.all(np.isfinite(pi)) and np.all(pi > 0)


# ------------------------------------------------------- valor e inversa

@pytest.mark.parametrize("x", [-3.0, -0.4, 0.0, 0.7, 2.5])
def test_valor_inversa_roundtrip(x):
    for th in [TK92, Theta(0.50, 4.00, 0.40), Theta(1.00, 1.00, 1.00)]:
        for r0 in (0.0, 0.1):
            assert value_inv(value(x, th, r0), th, r0) == pytest.approx(x, abs=1e-10)


# ------------------------------------------------------------ aninhamento

def test_aninhamento_neutro_ao_risco():
    # Proposição 3.2: theta = (1,1,1) ordena pela média.
    r = np.random.default_rng(0).standard_t(4, 750) * 0.01
    ce = certainty_equivalent(r, Theta(1.0, 1.0, 1.0), r0=0.0)
    assert ce == pytest.approx(np.mean(r), abs=1e-10)


def test_aninhamento_utilidade_esperada():
    # Proposição 3.1: delta = 1, lam = 1 => EU com utilidade de potência.
    r = np.random.default_rng(1).normal(0.0005, 0.01, 500)
    th = Theta(0.88, 1.0, 1.0)
    assert cpt_functional(r, th, 0.0) == pytest.approx(
        float(np.mean(value(r, th, 0.0))), rel=1e-10)


# --------------------------------------------------------- degenerescências

def test_homogeneidade_escala():
    # Proposição 4: C(cR) = c C(R) com r0 = 0 — a degenerescência de escala
    # que obriga a normalização a vol-alvo ex ante (§3.1).
    r = np.random.default_rng(2).standard_t(5, 1000) * 0.01
    ce = certainty_equivalent(r, TK92)
    for c in (0.5, 2.0, 10.0):
        assert certainty_equivalent(c * r, TK92) == pytest.approx(c * ce, rel=1e-10)


def test_covariancia_por_translacao():
    # C(R + c; r0 + c) = C(R; r0) + c — sanidade do tratamento de r0.
    r = np.random.default_rng(8).standard_t(4, 600) * 0.01
    c = 0.005
    assert certainty_equivalent(r + c, TK92, r0=c) == pytest.approx(
        certainty_equivalent(r, TK92, r0=0.0) + c, abs=1e-12)


def test_amplificacao_reproduz_tabela_2():
    # A Tabela 2 do paper na precisão impressa. Se este teste falhar,
    # ou o código ou a tabela está errado — e a tabela sai deste código.
    impresso = {(250, 0.40): 34.5, (250, 0.61): 14.7, (250, 0.80): 4.9,
                (1250, 0.40): 139.3, (1250, 0.61): 45.4, (1250, 0.80): 10.1,
                (5000, 0.40): 474.1, (5000, 0.61): 124.4, (5000, 0.80): 19.5,
                (25000, 0.40): 2002.3, (25000, 0.61): 412.2, (25000, 0.80): 42.7}
    for (T, d), val in impresso.items():
        assert round(amplification(T, d), 1) == val


def test_pior_dia_carrega_5_4_porcento():
    # Claim do §3.2: T = 5000, delta = 0.5 => pi_1 ~ 0.054 (270x a prob. empírica).
    pi1 = decision_weights(5000, 2500, Theta(0.88, 2.25, 0.61, delta_minus=0.5))[0]
    assert pi1 == pytest.approx(0.054, abs=5e-4)
    assert pi1 * 5000 == pytest.approx(270.0, rel=0.01)


# ------------------------------------- dominância estocástica de 1a ordem

def test_fosd_por_deslocamento():
    # Se X domina Y em 1a ordem, C(X) > C(Y) em TODO theta. A CPT cumulativa
    # preserva FOSD por construção; a pontual, não. (Teste exigido no §9.)
    x = np.random.default_rng(3).standard_t(4, 800) * 0.01
    y = x - 0.002
    for th in GRID:
        assert certainty_equivalent(x, th) > certainty_equivalent(y, th)


def test_fosd_melhora_de_uma_observacao():
    # Melhorar só a pior observação => dominância fraca => CE não pode cair;
    # como pi_1 > 0, deve subir estritamente.
    x = np.random.default_rng(4).standard_t(4, 800) * 0.01
    y = x.copy()
    y[np.argmin(y)] += 0.001
    for th in GRID:
        assert certainty_equivalent(y, th) > certainty_equivalent(x, th)


# ------------------------------------------------------------------- GPD

def test_gpd_recupera_forma():
    # Estabilidade de limiar: excedências de uma GPD acima de qualquer limiar
    # seguem GPD com o mesmo xi. n_exceed = 2000 => SE(xi) ~ 0.03.
    x = genpareto.rvs(c=0.30, scale=1.0, size=5000,
                      random_state=np.random.default_rng(5))
    u = float(np.quantile(x, 0.60))
    fit = fit_gpd_tail(x, u)
    assert fit.xi == pytest.approx(0.30, abs=0.10)
    assert fit.n_exceed == int(np.sum(x > u))
    assert fit.se_xi > 0 and fit.se_sigma > 0


def test_gpd_poucos_pontos_levanta_erro():
    x = np.random.default_rng(10).normal(size=100)
    with pytest.raises(ValueError):
        fit_gpd_tail(x, float(np.quantile(x, 0.95)))   # ~5 excedências


def test_quantis_semiparametricos():
    r = np.sort(np.random.default_rng(6).standard_t(3, 2000) * 0.01)
    k = 200
    q = semiparametric_quantiles(r, tail_frac=0.10)
    assert np.all(np.diff(q) >= -1e-12)            # monotonia (splice contínuo)
    assert np.allclose(q[k:-k], r[k:-k])           # interior intacto
    assert np.all(np.isfinite(q))
    assert not np.allclose(q[:k], r[:k])           # caudas de fato ajustadas
    assert not np.allclose(q[-k:], r[-k:])


def test_ce_semiparametrico_roda_e_difere():
    # A correção do §3.2 muda o CE (os pesos de cauda incidem sobre quantis
    # ajustados, não sobre a realização), mas não pode explodir.
    r = np.random.default_rng(7).standard_t(3, 2000) * 0.01
    ce_emp = certainty_equivalent(r, TK92)
    ce_gpd = certainty_equivalent(r, TK92, tail_frac=0.10)
    assert np.isfinite(ce_gpd)
    assert ce_gpd != ce_emp
    assert abs(ce_gpd - ce_emp) < 10 * abs(ce_emp)   # mesma ordem de grandeza


def test_mean_excess_exponencial_constante():
    # Exponencial (xi = 0): mean excess constante = escala. Âncora do plot.
    x = np.random.default_rng(9).exponential(scale=2.0, size=20000)
    _, e = mean_excess(x, thresholds=np.quantile(x, [0.5, 0.7, 0.9]))
    assert np.allclose(e, 2.0, rtol=0.15)


# ------------------------------------------------------------------- golden

def test_golden_exemplo_canonico():
    """Golden canonico (substitui o do §21, irrecuperavel): amostra minima
    presa a TK92 com r0 = 0. Codigo, paper e documento didatico citam
    exatamente estes numeros; make_golden.py emite o bloco LaTeX. Se este
    teste falhar, um dos tres artefatos divergiu.

    Forma fechada, a mao a partir das Eqs. (1) a (5), com T = 4 e m = 2:
      pi = [w(1/4), w(1/2)-w(1/4), w(1/2)-w(1/4), w(1/4)]
      V  = pi1(-lam 0.04^a) + pi2(-lam 0.01^a) + pi3(0.01^a) + pi4(0.03^a)
      CE = -(-V / lam)^(1/a)
    """
    r = np.array([-0.04, -0.01, 0.01, 0.03])
    th = TK92                                    # (0.88, 2.25, 0.61), r0 = 0

    pi = decision_weights(4, 2, th)
    w14, w12 = prelec(0.25, th.delta), prelec(0.50, th.delta)
    assert np.allclose(pi, [w14, w12 - w14, w12 - w14, w14], atol=1e-15)
    assert np.sum(pi) == pytest.approx(0.898966571795, abs=1e-12)  # subcerteza

    V = cpt_functional(r, th, 0.0)
    V_fechado = (w14 * (-th.lam * 0.04 ** th.alpha)
                 + (w12 - w14) * (-th.lam * 0.01 ** th.alpha)
                 + (w12 - w14) * (0.01 ** th.alpha)
                 + w14 * (0.03 ** th.alpha))
    assert V == pytest.approx(V_fechado, abs=1e-15)

    # Ancoras entre artefatos, na precisao impressa e acima dela:
    assert V == pytest.approx(-0.0289491452, abs=1e-10)
    assert round(V, 5) == -0.02895
    CE = certainty_equivalent(r, th, 0.0)
    assert CE == pytest.approx(-0.0071064285, abs=1e-10)
    assert round(CE * 100, 4) == -0.7106
