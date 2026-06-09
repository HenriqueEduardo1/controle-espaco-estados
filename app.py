from __future__ import annotations

import ast
import re
from dataclasses import dataclass, field
from typing import List, Sequence, Tuple

import streamlit as st
import sympy as sp

s = sp.symbols("s")
LOCALS = {"i": sp.I, "j": sp.I, "I": sp.I}

# =============================================================================
# Configuração visual
# =============================================================================

st.set_page_config(
    page_title="Sistemas de Controle",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
        .main-title {
            font-size: 2.15rem;
            font-weight: 800;
            margin-bottom: 0.15rem;
        }
        .subtitle {
            color: #666;
            font-size: 1.03rem;
            margin-bottom: 1.2rem;
        }
        .step-card {
            border: 1px solid rgba(128,128,128,0.25);
            border-radius: 18px;
            padding: 1rem 1.15rem;
            background: rgba(128,128,128,0.055);
            margin: 0.65rem 0 1rem 0;
        }
        .result-card {
            border: 1px solid rgba(128,128,128,0.32);
            border-radius: 20px;
            padding: 1rem 1.2rem;
            background: rgba(128,128,128,0.075);
            margin: 0.8rem 0;
        }
        .ok-box {
            border-left: 6px solid #18a058;
            background: rgba(24,160,88,0.09);
            padding: 0.85rem 1rem;
            border-radius: 10px;
            margin: 0.6rem 0;
        }
        .bad-box {
            border-left: 6px solid #d03050;
            background: rgba(208,48,80,0.09);
            padding: 0.85rem 1rem;
            border-radius: 10px;
            margin: 0.6rem 0;
        }
        .warn-box {
            border-left: 6px solid #f0a020;
            background: rgba(240,160,32,0.11);
            padding: 0.85rem 1rem;
            border-radius: 10px;
            margin: 0.6rem 0;
        }
        .mini-title {
            font-weight: 760;
            font-size: 1.05rem;
            margin: 0.2rem 0 0.35rem 0;
        }
        .small-note {
            color: #777;
            font-size: 0.92rem;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

# =============================================================================
# Relatório para download
# =============================================================================

@dataclass
class Report:
    lines: List[str] = field(default_factory=list)

    def h1(self, text: str) -> None:
        self.lines.append(f"# {text}\n\n")

    def h2(self, text: str) -> None:
        self.lines.append(f"\n## {text}\n\n")

    def h3(self, text: str) -> None:
        self.lines.append(f"\n### {text}\n\n")

    def p(self, text: str = "") -> None:
        self.lines.append(f"{text}\n\n")

    def latex(self, expr: str) -> None:
        self.lines.append(f"$$\n{expr}\n$$\n\n")

    def text(self) -> str:
        return "".join(self.lines)

# =============================================================================
# Parsing e formatação
# =============================================================================

def sympify_num(txt: str) -> sp.Expr:
    txt = txt.strip().replace("^", "**")
    if not txt:
        raise ValueError("entrada vazia")
    return sp.sympify(txt, locals=LOCALS)


def parse_matrix(txt: str) -> sp.Matrix:
    txt = txt.strip()
    if not txt:
        raise ValueError("matriz vazia")

    if txt.startswith("["):
        try:
            obj = ast.literal_eval(txt.replace("i", "j"))
            return sp.Matrix(obj)
        except Exception:
            pass

    rows = [r.strip() for r in txt.split(";") if r.strip()]
    data = []
    for row in rows:
        parts = [p for p in re.split(r"[\s,]+", row) if p]
        data.append([sympify_num(p) for p in parts])

    if not data:
        raise ValueError("não foi possível ler a matriz")
    if len({len(r) for r in data}) != 1:
        raise ValueError("todas as linhas precisam ter o mesmo número de colunas")
    return sp.Matrix(data)


def parse_coeffs(txt: str) -> List[sp.Expr]:
    txt = txt.strip()
    if not txt:
        raise ValueError("coeficientes vazios")
    if txt.startswith("["):
        obj = ast.literal_eval(txt.replace("i", "j"))
        return [sympify_num(str(x).replace("j", "I")) for x in obj]
    return [sympify_num(p) for p in re.split(r"[\s,]+", txt) if p]


def parse_poles(txt: str) -> List[sp.Expr]:
    txt = txt.strip()
    if not txt:
        return []
    if txt.startswith("["):
        obj = ast.literal_eval(txt.replace("i", "j"))
        return [sympify_num(str(x).replace("j", "I")) for x in obj]
    return [sympify_num(p.strip()) for p in txt.replace(";", ",").split(",") if p.strip()]


def latex_obj(obj) -> str:
    return sp.latex(sp.simplify(obj))


def sstr(obj) -> str:
    return sp.sstr(sp.simplify(obj))


def approx_text(obj, digits: int = 6) -> str:
    return sp.sstr(sp.N(obj, digits))


def latex_matrix(name: str, M: sp.Matrix, report: Report | None = None) -> None:
    st.latex(f"{name} = {latex_obj(M)}")
    if report:
        report.latex(f"{name} = {sp.latex(M)}")


def latex_equation(eq: str, report: Report | None = None) -> None:
    st.latex(eq)
    if report:
        report.latex(eq)


def text_box(text: str, kind: str = "step") -> None:
    cls = {"ok": "ok-box", "bad": "bad-box", "warn": "warn-box", "step": "step-card", "result": "result-card"}.get(kind, "step-card")
    st.markdown(f"<div class='{cls}'>{text}</div>", unsafe_allow_html=True)


def section_step(title: str, text: str | None = None) -> None:
    st.markdown(f"<div class='mini-title'>{title}</div>", unsafe_allow_html=True)
    if text:
        st.markdown(text)


def list_latex_items(items: Sequence[str]) -> None:
    for item in items:
        st.latex(item)

# =============================================================================
# Núcleo matemático
# =============================================================================

def validate_dimensions(A: sp.Matrix, B: sp.Matrix, C: sp.Matrix) -> None:
    if A.rows != A.cols:
        raise ValueError("A deve ser quadrada.")
    if B.rows != A.rows:
        raise ValueError("B deve ter o mesmo número de linhas de A.")
    if C.cols != A.cols:
        raise ValueError("C deve ter o mesmo número de colunas de A.")


def matriz_controlabilidade(A: sp.Matrix, B: sp.Matrix) -> sp.Matrix:
    return sp.Matrix.hstack(*[(A ** k) * B for k in range(A.rows)])


def matriz_observabilidade(A: sp.Matrix, C: sp.Matrix) -> sp.Matrix:
    return sp.Matrix.vstack(*[C * (A ** k) for k in range(A.rows)])


def poly_caracteristico(A: sp.Matrix) -> sp.Poly:
    return sp.Poly(sp.expand((s * sp.eye(A.rows) - A).det()), s)


def poly_desejado(polos: Sequence[sp.Expr]) -> sp.Poly:
    return sp.Poly(sp.expand(sp.prod(s - p for p in polos)), s)


def avaliar_poly_em_A(poly: sp.Poly, A: sp.Matrix) -> Tuple[sp.Matrix, List[Tuple[int, sp.Expr, sp.Matrix]]]:
    n = A.rows
    degree = poly.degree()
    coeffs = poly.all_coeffs()
    total = sp.zeros(n)
    terms: List[Tuple[int, sp.Expr, sp.Matrix]] = []

    for idx, coef in enumerate(coeffs):
        power = degree - idx
        base = A ** power if power > 0 else sp.eye(n)
        term = sp.simplify(coef * base)
        total += term
        terms.append((power, sp.simplify(coef), term))

    return sp.simplify(total), terms


def autovalores_lista(M: sp.Matrix) -> List[Tuple[sp.Expr, int]]:
    return [(sp.simplify(ev), mult) for ev, mult in M.eigenvals().items()]


def classificar_estabilidade(A: sp.Matrix) -> Tuple[str, str]:
    vals: List[complex] = []
    for ev, mult in A.eigenvals().items():
        for _ in range(mult):
            vals.append(complex(sp.N(ev, 14)))

    tol = 1e-9
    if all(v.real < -tol for v in vals):
        return "estável assintoticamente", "ok"
    if any(v.real > tol for v in vals):
        return "instável", "bad"
    return "caso limítrofe: não é possível concluir estabilidade assintótica apenas como estritamente negativa", "warn"


def poly_factor_latex(poly_or_expr) -> Tuple[str, str]:
    expr = poly_or_expr.as_expr() if isinstance(poly_or_expr, sp.Poly) else poly_or_expr
    expanded = sp.expand(expr)
    factored = sp.factor(expanded)
    return sp.latex(expanded), sp.latex(factored)

# =============================================================================
# Renderizadores detalhados
# =============================================================================

def render_modelo(A: sp.Matrix, B: sp.Matrix, C: sp.Matrix, report: Report) -> None:
    validate_dimensions(A, B, C)
    st.subheader("Modelo informado")
    latex_equation(r"\dot{x}=Ax+Bu", report)
    latex_equation(r"y=Cx", report)
    text_box(
        f"Ordem do sistema: <b>n = {A.rows}</b>. Entradas: <b>{B.cols}</b>. Saídas: <b>{C.rows}</b>.",
        "result",
    )
    section_step("Matrizes usadas no cálculo")
    latex_matrix("A", A, report)
    latex_matrix("B", B, report)
    latex_matrix("C", C, report)


def render_polinomio_estabilidade(A: sp.Matrix, report: Report) -> sp.Poly:
    report.h2("Polinômio característico e estabilidade")
    st.subheader("1) Polinômio característico e estabilidade")

    n = A.rows
    I = sp.eye(n)
    sI = s * I
    sI_A = sI - A

    with st.expander("Passo 1 — Montar a matriz sI − A", expanded=True):
        section_step("1.1 Identidade")
        latex_matrix("I", I, report)
        section_step("1.2 Multiplicar por s")
        latex_equation(r"sI = s\cdot I", report)
        latex_matrix("sI", sI, report)
        section_step("1.3 Subtrair A")
        latex_equation(r"sI-A = sI - A", report)
        latex_matrix("sI-A", sI_A, report)

    with st.expander("Passo 2 — Calcular det(sI − A)", expanded=True):
        det_expr = sp.expand(sI_A.det())
        poly = sp.Poly(det_expr, s)
        exp_ltx, fac_ltx = poly_factor_latex(poly)
        latex_equation(r"p(s)=\det(sI-A)", report)
        latex_equation(r"p(s)=\det\left(" + sp.latex(sI_A) + r"\right)", report)
        latex_equation(r"p(s)=" + exp_ltx, report)
        if sp.factor(det_expr) != det_expr:
            section_step("Forma fatorada")
            latex_equation(r"p(s)=" + fac_ltx, report)
        section_step("Leitura dos coeficientes")
        coeffs = poly.all_coeffs()
        powers = list(range(poly.degree(), -1, -1))
        parts = []
        for power, coef in zip(powers, coeffs):
            if power == 0:
                parts.append(f"{sp.latex(coef)}")
            elif power == 1:
                parts.append(f"{sp.latex(coef)}s")
            else:
                parts.append(f"{sp.latex(coef)}s^{power}")
        st.markdown("O polinômio foi expandido juntando os termos:")
        st.code(" + ".join([sstr(sp.expand(coef * s**power)) for power, coef in zip(powers, coeffs)]))
        report.p("Coeficientes de p(s): " + ", ".join(sstr(c) for c in coeffs))

    with st.expander("Passo 3 — Obter autovalores e concluir estabilidade", expanded=True):
        st.markdown("Os autovalores de A são as raízes de p(s). Assim, resolvemos:")
        latex_equation(r"p(s)=0", report)
        for idx, (ev, mult) in enumerate(autovalores_lista(A), start=1):
            re_part = sp.re(ev)
            sign_text = "negativa" if complex(sp.N(re_part)).real < 0 else "positiva" if complex(sp.N(re_part)).real > 0 else "nula"
            st.markdown(f"**Autovalor {idx}:**")
            latex_equation(r"\lambda_" + str(idx) + r"=" + sp.latex(ev), report)
            st.markdown(f"Aproximação: `{approx_text(ev)}`. Multiplicidade: `{mult}`. Parte real: `{approx_text(re_part)}` ({sign_text}).")
            report.p(f"lambda_{idx} = {sstr(ev)}, mult. {mult}, parte real {sstr(re_part)}")

        status, kind = classificar_estabilidade(A)
        st.markdown("Critério usado: em tempo contínuo, o sistema é assintoticamente estável quando todos os autovalores de A têm parte real negativa.")
        text_box(f"Conclusão: o sistema é <b>{status}</b>.", kind)
        report.p(f"Conclusão: sistema {status}.")

    return poly


def render_controlabilidade(A: sp.Matrix, B: sp.Matrix, report: Report) -> Tuple[sp.Matrix, int]:
    report.h2("Controlabilidade")
    st.subheader("2) Matriz de controlabilidade")
    n = A.rows

    latex_equation(r"U=\begin{bmatrix}B&AB&A^2B&\cdots&A^{n-1}B\end{bmatrix}", report)
    blocks = []

    with st.expander("Passo 1 — Calcular cada bloco da matriz U", expanded=True):
        for k in range(n):
            block = sp.simplify((A ** k) * B)
            blocks.append(block)
            section_step(f"Bloco {k+1}: A^{k}B")
            if k == 0:
                st.markdown("Como A⁰ = I, então o primeiro bloco é o próprio B:")
                latex_equation(r"A^0B=IB=B", report)
                latex_matrix(r"A^0B", block, report)
            else:
                st.markdown("Primeiro calculamos a potência de A:")
                latex_matrix(f"A^{k}", A ** k, report)
                st.markdown("Depois multiplicamos essa potência por B:")
                latex_equation(r"A^" + str(k) + r"B = " + sp.latex(A ** k) + sp.latex(B), report)
                latex_matrix(f"A^{k}B", block, report)

    U = sp.Matrix.hstack(*blocks)
    rank = U.rank()
    detU = U.det() if U.rows == U.cols else None

    with st.expander("Passo 2 — Montar U e verificar se o posto é n", expanded=True):
        st.markdown("Agora os blocos são colocados lado a lado:")
        latex_matrix("U", U, report)
        if detU is not None:
            st.markdown("Como U é quadrada, podemos usar o determinante como teste direto:")
            latex_equation(r"\det(U)=" + sp.latex(detU), report)
            if detU != 0:
                st.markdown("Como o determinante é diferente de zero, as colunas de U são linearmente independentes.")
            else:
                st.markdown("Como o determinante é zero, o posto precisa ser analisado diretamente.")
        latex_equation(r"\operatorname{posto}(U)=" + sp.latex(rank), report)
        latex_equation(r"n=" + sp.latex(n), report)
        if rank == n:
            text_box(f"Conclusão: posto(U) = {rank} = n. O sistema é <b>controlável</b>.", "ok")
        else:
            text_box(f"Conclusão: posto(U) = {rank} &lt; n. O sistema <b>não é controlável</b>.", "bad")
        report.p(f"posto(U) = {rank}; n = {n}.")

    return U, rank


def render_observabilidade(A: sp.Matrix, C: sp.Matrix, report: Report) -> Tuple[sp.Matrix, int]:
    report.h2("Observabilidade")
    st.subheader("3) Matriz de observabilidade")
    n = A.rows

    latex_equation(r"V=\begin{bmatrix}C\\CA\\CA^2\\\vdots\\CA^{n-1}\end{bmatrix}", report)
    blocks = []

    with st.expander("Passo 1 — Calcular cada bloco da matriz V", expanded=True):
        for k in range(n):
            block = sp.simplify(C * (A ** k))
            blocks.append(block)
            section_step(f"Bloco {k+1}: CA^{k}")
            if k == 0:
                st.markdown("Como A⁰ = I, então o primeiro bloco é o próprio C:")
                latex_equation(r"CA^0=CI=C", report)
                latex_matrix(r"CA^0", block, report)
            else:
                st.markdown("Primeiro calculamos a potência de A:")
                latex_matrix(f"A^{k}", A ** k, report)
                st.markdown("Depois multiplicamos C por essa potência:")
                latex_equation(r"CA^" + str(k) + r" = " + sp.latex(C) + sp.latex(A ** k), report)
                latex_matrix(f"CA^{k}", block, report)

    V = sp.Matrix.vstack(*blocks)
    rank = V.rank()
    detV = V.det() if V.rows == V.cols else None

    with st.expander("Passo 2 — Montar V e verificar se o posto é n", expanded=True):
        st.markdown("Agora os blocos são empilhados verticalmente:")
        latex_matrix("V", V, report)
        if detV is not None:
            st.markdown("Como V é quadrada, podemos usar o determinante como teste direto:")
            latex_equation(r"\det(V)=" + sp.latex(detV), report)
            if detV != 0:
                st.markdown("Como o determinante é diferente de zero, as linhas/blocos de V são linearmente independentes.")
            else:
                st.markdown("Como o determinante é zero, o posto precisa ser analisado diretamente.")
        latex_equation(r"\operatorname{posto}(V)=" + sp.latex(rank), report)
        latex_equation(r"n=" + sp.latex(n), report)
        if rank == n:
            text_box(f"Conclusão: posto(V) = {rank} = n. O sistema é <b>observável</b>.", "ok")
        else:
            text_box(f"Conclusão: posto(V) = {rank} &lt; n. O sistema <b>não é observável</b>.", "bad")
        report.p(f"posto(V) = {rank}; n = {n}.")

    return V, rank


def render_resumo(A: sp.Matrix, poly: sp.Poly, urank: int, vrank: int, report: Report) -> None:
    st.subheader("Resumo interpretativo")
    status, kind = classificar_estabilidade(A)
    msg = (
        f"O polinômio característico obtido foi <b>{sp.sstr(poly.as_expr())}</b>. "
        f"Pelos autovalores, o sistema é <b>{status}</b>. "
        f"A controlabilidade ficou com posto(U) = <b>{urank}</b> e a observabilidade com posto(V) = <b>{vrank}</b>."
    )
    text_box(msg, kind if kind != "bad" else "warn")
    report.h2("Resumo")
    report.p(msg.replace("<b>", "").replace("</b>", ""))


def render_analysis(A: sp.Matrix, B: sp.Matrix, C: sp.Matrix, title: str, report: Report) -> Tuple[sp.Poly, sp.Matrix, sp.Matrix, int, int]:
    report.h1(title)
    st.header(title)
    render_modelo(A, B, C, report)
    poly = render_polinomio_estabilidade(A, report)
    U, urank = render_controlabilidade(A, B, report)
    V, vrank = render_observabilidade(A, C, report)
    render_resumo(A, poly, urank, vrank, report)
    return poly, U, V, urank, vrank

# =============================================================================
# Projeto por Ackermann
# =============================================================================

def render_polos_desejados(polos: Sequence[sp.Expr], prefix: str, report: Report) -> None:
    for i, p in enumerate(polos, start=1):
        latex_equation(prefix + "_" + str(i) + "=" + sp.latex(p), report)
        st.markdown(f"Aproximação do polo {i}: `{approx_text(p)}`")


def render_qA(poly: sp.Poly, A: sp.Matrix, name: str, report: Report) -> sp.Matrix:
    qA, terms = avaliar_poly_em_A(poly, A)
    degree = poly.degree()
    st.markdown(f"Como {name}(s) tem grau {degree}, substituímos s por A e o termo constante por I:")
    latex_equation(name + r"(A)=" + sp.latex(poly.as_expr()).replace("s", "A"), report)

    for power, coef, term in terms:
        if coef == 0:
            continue
        if power == 0:
            label = f"{sp.latex(coef)}I"
            explanation = "termo constante multiplicando a identidade"
        elif power == 1:
            label = f"{sp.latex(coef)}A"
            explanation = "termo de grau 1"
        else:
            label = f"{sp.latex(coef)}A^{power}"
            explanation = f"termo de grau {power}"
        section_step(f"Termo: {label}", explanation)
        latex_equation(label + "=" + sp.latex(term), report)

    section_step("Somando todos os termos")
    latex_matrix(name + r"(A)", qA, report)
    return qA


def render_K(A: sp.Matrix, B: sp.Matrix, polos: Sequence[sp.Expr], convention: str, report: Report) -> sp.Matrix | None:
    report.h2("Projeto da realimentação de estados K")
    st.subheader("4) Projeto da realimentação de estados K")
    n = A.rows

    if B.cols != 1:
        text_box("Este app implementa o cálculo de K por Ackermann para sistemas SISO, isto é, B com uma única coluna.", "bad")
        return None
    if len(polos) != n:
        text_box(f"Foram informados {len(polos)} polos, mas o sistema tem ordem n = {n}. Informe exatamente {n} polos.", "bad")
        return None

    with st.expander("Passo 1 — Construir o polinômio desejado", expanded=True):
        st.markdown("A realimentação deve deslocar os polos de malha fechada para os polos desejados.")
        render_polos_desejados(polos, "p", report)
        latex_equation(r"q_c(s)=\prod_{i=1}^{n}(s-p_i)", report)
        factors = "".join([r"\left(" + sp.latex(s - p) + r"\right)" for p in polos])
        latex_equation(r"q_c(s)=" + factors, report)
        q = poly_desejado(polos)
        exp_ltx, fac_ltx = poly_factor_latex(q)
        latex_equation(r"q_c(s)=" + exp_ltx, report)
        if fac_ltx != exp_ltx:
            latex_equation(r"q_c(s)=" + fac_ltx, report)

    with st.expander("Passo 2 — Verificar controlabilidade e calcular U⁻¹", expanded=True):
        U = matriz_controlabilidade(A, B)
        latex_matrix("U", U, report)
        latex_equation(r"\operatorname{posto}(U)=" + sp.latex(U.rank()), report)
        if U.rank() < n:
            text_box("Como posto(U) < n, o sistema não é controlável. O cálculo de K por Ackermann não pode ser aplicado.", "bad")
            return None
        Uinv = sp.simplify(U.inv())
        st.markdown("Como o sistema é controlável, podemos inverter U:")
        latex_matrix(r"U^{-1}", Uinv, report)

    with st.expander("Passo 3 — Calcular q_c(A)", expanded=True):
        qA = render_qA(q, A, "q_c", report)

    with st.expander("Passo 4 — Aplicar Ackermann", expanded=True):
        eT = sp.zeros(1, n)
        eT[0, n - 1] = 1
        latex_equation(r"e_n^T=\begin{bmatrix}0&0&\cdots&1\end{bmatrix}", report)
        latex_matrix(r"e_n^T", eT, report)
        row = sp.simplify(eT * Uinv)
        raw = sp.simplify(row * qA)

        st.markdown("Primeiro multiplicamos o vetor seletor por U⁻¹:")
        latex_equation(r"e_n^TU^{-1}=" + sp.latex(row), report)
        st.markdown("Depois multiplicamos por q_c(A):")
        latex_equation(r"e_n^TU^{-1}q_c(A)=" + sp.latex(raw), report)

        if convention.startswith("u = Kx"):
            st.markdown("Usando a convenção da apostila/lista, a malha fechada é A + BK. Por isso entra o sinal negativo na fórmula:")
            latex_equation(r"K=-e_n^TU^{-1}q_c(A)", report)
            K = sp.simplify(-raw)
            Acl = sp.simplify(A + B * K)
            mf_formula = r"A_{mf}=A+BK"
        else:
            st.markdown("Usando a convenção clássica u = -Kx + r, a malha fechada é A - BK:")
            latex_equation(r"K=e_n^TU^{-1}q_c(A)", report)
            K = raw
            Acl = sp.simplify(A - B * K)
            mf_formula = r"A_{mf}=A-BK"

        latex_matrix("K", K, report)

    with st.expander("Passo 5 — Conferir os polos obtidos", expanded=True):
        latex_equation(mf_formula, report)
        latex_matrix(r"A_{mf}", Acl, report)
        poly_mf = sp.Poly(sp.expand((s * sp.eye(n) - Acl).det()), s)
        latex_equation(r"\det(sI-A_{mf})=" + sp.latex(poly_mf.as_expr()), report)
        st.markdown("As raízes desse polinômio devem coincidir com os polos desejados:")
        for i, (ev, mult) in enumerate(autovalores_lista(Acl), start=1):
            latex_equation(r"\lambda_" + str(i) + r"=" + sp.latex(ev), report)
            st.markdown(f"Aproximação: `{approx_text(ev)}`. Multiplicidade: `{mult}`.")
        text_box("Se os polos conferidos são os mesmos polos desejados, o ganho K foi calculado corretamente.", "ok")

    return K


def render_L(A: sp.Matrix, C: sp.Matrix, polos: Sequence[sp.Expr], report: Report) -> sp.Matrix | None:
    report.h2("Projeto do observador de estados L")
    st.subheader("5) Projeto do observador de estados L")
    n = A.rows

    if C.rows != 1:
        text_box("Este app implementa o cálculo de L por Ackermann para sistemas SISO, isto é, C com uma única linha.", "bad")
        return None
    if len(polos) != n:
        text_box(f"Foram informados {len(polos)} polos, mas o sistema tem ordem n = {n}. Informe exatamente {n} polos.", "bad")
        return None

    with st.expander("Passo 1 — Relacionar o observador com o erro de estimação", expanded=True):
        latex_equation(r"\dot{\hat{x}}=A\hat{x}+Bu+L(y-C\hat{x})", report)
        latex_equation(r"e=x-\hat{x}", report)
        latex_equation(r"\dot{e}=(A-LC)e", report)
        st.markdown("Portanto, escolhemos L para que os autovalores de A − LC sejam os polos desejados do observador.")

    with st.expander("Passo 2 — Construir o polinômio desejado do observador", expanded=True):
        render_polos_desejados(polos, "p", report)
        latex_equation(r"q_o(s)=\prod_{i=1}^{n}(s-p_i)", report)
        factors = "".join([r"\left(" + sp.latex(s - p) + r"\right)" for p in polos])
        latex_equation(r"q_o(s)=" + factors, report)
        q = poly_desejado(polos)
        exp_ltx, fac_ltx = poly_factor_latex(q)
        latex_equation(r"q_o(s)=" + exp_ltx, report)
        if fac_ltx != exp_ltx:
            latex_equation(r"q_o(s)=" + fac_ltx, report)

    with st.expander("Passo 3 — Verificar observabilidade e calcular V⁻¹", expanded=True):
        V = matriz_observabilidade(A, C)
        latex_matrix("V", V, report)
        latex_equation(r"\operatorname{posto}(V)=" + sp.latex(V.rank()), report)
        if V.rank() < n:
            text_box("Como posto(V) < n, o sistema não é observável. O cálculo de L por Ackermann não pode ser aplicado.", "bad")
            return None
        Vinv = sp.simplify(V.inv())
        st.markdown("Como o sistema é observável, podemos inverter V:")
        latex_matrix(r"V^{-1}", Vinv, report)

    with st.expander("Passo 4 — Calcular q_o(A)", expanded=True):
        qA = render_qA(q, A, "q_o", report)

    with st.expander("Passo 5 — Aplicar Ackermann para o observador", expanded=True):
        e = sp.zeros(n, 1)
        e[n - 1, 0] = 1
        latex_equation(r"e_n=\begin{bmatrix}0&0&\cdots&1\end{bmatrix}^T", report)
        latex_matrix(r"e_n", e, report)
        st.markdown("Para o observador, usamos a forma dual:")
        latex_equation(r"L=q_o(A)V^{-1}e_n", report)
        inter = sp.simplify(Vinv * e)
        L = sp.simplify(qA * inter)
        st.markdown("Primeiro calculamos V⁻¹eₙ:")
        latex_equation(r"V^{-1}e_n=" + sp.latex(inter), report)
        st.markdown("Depois multiplicamos por q_o(A):")
        latex_equation(r"q_o(A)V^{-1}e_n=" + sp.latex(L), report)
        latex_matrix("L", L, report)

    with st.expander("Passo 6 — Conferir os polos do observador", expanded=True):
        Aobs = sp.simplify(A - L * C)
        latex_equation(r"A_{obs}=A-LC", report)
        latex_matrix(r"A_{obs}", Aobs, report)
        poly_obs = sp.Poly(sp.expand((s * sp.eye(n) - Aobs).det()), s)
        latex_equation(r"\det(sI-A_{obs})=" + sp.latex(poly_obs.as_expr()), report)
        st.markdown("As raízes desse polinômio devem coincidir com os polos desejados do observador:")
        for i, (ev, mult) in enumerate(autovalores_lista(Aobs), start=1):
            latex_equation(r"\lambda_" + str(i) + r"=" + sp.latex(ev), report)
            st.markdown(f"Aproximação: `{approx_text(ev)}`. Multiplicidade: `{mult}`.")
        text_box("Se os polos conferidos são os mesmos polos desejados, o ganho L foi calculado corretamente.", "ok")

    return L

# =============================================================================
# Função de transferência e forma canônica controlável
# =============================================================================

def poly_from_coeffs(coeffs: Sequence[sp.Expr]) -> sp.Poly:
    degree = len(coeffs) - 1
    expr = sum(coef * s ** (degree - i) for i, coef in enumerate(coeffs))
    return sp.Poly(sp.expand(expr), s)


def controllable_canonical_from_tf(num_coeffs: Sequence[sp.Expr], den_coeffs: Sequence[sp.Expr]) -> Tuple[sp.Matrix, sp.Matrix, sp.Matrix, sp.Expr, sp.Poly, sp.Poly, sp.Poly]:
    num = poly_from_coeffs(num_coeffs)
    den = poly_from_coeffs(den_coeffs)
    if den.LC() == 0:
        raise ValueError("denominador inválido")

    # Normalização para denominador mônico
    lead = den.LC()
    num = sp.Poly(sp.expand(num.as_expr() / lead), s)
    den = sp.Poly(sp.expand(den.as_expr() / lead), s)

    n = den.degree()
    if num.degree() > n:
        raise ValueError("a função de transferência é imprópria: grau do numerador maior que o denominador")

    # Se houver termo direto, retira D do numerador: N = D*Den + R
    D = sp.Integer(0)
    remainder = num
    if num.degree() == n:
        D = sp.simplify(num.LC())
        remainder = sp.Poly(sp.expand(num.as_expr() - D * den.as_expr()), s)

    den_coeffs_monic = den.all_coeffs()  # [1, a1, a2, ..., an]
    a = den_coeffs_monic[1:]

    A = sp.zeros(n)
    for i in range(n - 1):
        A[i, i + 1] = 1
    A[n - 1, :] = sp.Matrix([[-a[-1 - j] for j in range(n)]])

    B = sp.zeros(n, 1)
    B[n - 1, 0] = 1

    # C = [b_n, b_{n-1}, ..., b_1] para R(s)=b1*s^(n-1)+...+bn
    rem_coeffs = remainder.all_coeffs()
    rem_coeffs = [sp.Integer(0)] * (n - len(rem_coeffs)) + rem_coeffs
    C = sp.Matrix([[rem_coeffs[-1 - j] for j in range(n)]])

    return A, B, C, sp.simplify(D), num, den, remainder


def render_transfer_function(num_coeffs: Sequence[sp.Expr], den_coeffs: Sequence[sp.Expr], report: Report) -> Tuple[sp.Matrix, sp.Matrix, sp.Matrix, sp.Expr]:
    report.h1("Forma canônica controlável")
    st.header("Forma canônica controlável a partir de G(s)")
    A, B, C, D, num, den, remainder = controllable_canonical_from_tf(num_coeffs, den_coeffs)
    n = den.degree()

    with st.expander("Passo 1 — Escrever a função de transferência", expanded=True):
        latex_equation(r"G(s)=\frac{N(s)}{D(s)}", report)
        latex_equation(r"N(s)=" + sp.latex(num.as_expr()), report)
        latex_equation(r"D(s)=" + sp.latex(den.as_expr()), report)
        latex_equation(r"G(s)=\frac{" + sp.latex(num.as_expr()) + r"}{" + sp.latex(den.as_expr()) + r"}", report)
        st.markdown("O denominador é escrito na forma mônica:")
        latex_equation(r"D(s)=s^n+a_1s^{n-1}+a_2s^{n-2}+\cdots+a_n", report)

    with st.expander("Passo 2 — Identificar os coeficientes do denominador", expanded=True):
        coeffs = den.all_coeffs()
        latex_equation(r"D(s)=" + sp.latex(den.as_expr()), report)
        for i, coef in enumerate(coeffs[1:], start=1):
            latex_equation(r"a_" + str(i) + "=" + sp.latex(coef), report)
        st.markdown("Esses coeficientes entram na última linha da matriz A, com sinal negativo e em ordem reversa:")
        latex_equation(r"\text{última linha de }A=\begin{bmatrix}-a_n&-a_{n-1}&\cdots&-a_1\end{bmatrix}", report)

    with st.expander("Passo 3 — Montar A e B", expanded=True):
        latex_equation(r"A=\begin{bmatrix}0&1&0&\cdots&0\\0&0&1&\cdots&0\\\vdots&\vdots&\vdots&\ddots&\vdots\\-a_n&-a_{n-1}&-a_{n-2}&\cdots&-a_1\end{bmatrix}", report)
        latex_equation(r"B=\begin{bmatrix}0\\0\\\vdots\\1\end{bmatrix}", report)
        latex_matrix("A", A, report)
        latex_matrix("B", B, report)

    with st.expander("Passo 4 — Montar C e D", expanded=True):
        st.markdown("O numerador que sobra após retirar possível termo direto é:")
        latex_equation(r"R(s)=N(s)-D\cdot D(s)=" + sp.latex(remainder.as_expr()), report)
        st.markdown("Para a forma canônica controlável usada aqui:")
        latex_equation(r"C=\begin{bmatrix}b_n&b_{n-1}&\cdots&b_1\end{bmatrix}", report)
        latex_matrix("C", C, report)
        latex_equation(r"D_{direto}=" + sp.latex(D), report)

    with st.expander("Passo 5 — Conferir polos e zeros de G(s)", expanded=True):
        st.markdown("Os polos são as raízes do denominador; os zeros são as raízes do numerador.")
        for i, root in enumerate(sp.nroots(den.as_expr()), start=1):
            st.markdown(f"**Polo {i}:** `{root}`")
        if num.degree() >= 1:
            for i, root in enumerate(sp.nroots(num.as_expr()), start=1):
                st.markdown(f"**Zero {i}:** `{root}`")
        else:
            st.markdown("O numerador é constante, então não há zeros finitos.")

    return A, B, C, D

# =============================================================================
# Interface
# =============================================================================

st.markdown("<div class='main-title'>Solver detalhado de Sistemas de Controle</div>", unsafe_allow_html=True)

with st.sidebar:
    st.header("Entrada")
    modo = st.radio(
        "Escolha o tipo de problema",
        [
            "Sistema A, B, C",
            "Função de transferência",
        ],
    )

    st.markdown("---")
    convention = st.radio(
        "Convenção para K",
        ["u = Kx + r  →  A_mf = A + BK", "u = -Kx + r  →  A_mf = A - BK"],
        index=0,
    )
    st.markdown("---")
    st.caption("Use `i` ou `j` para polos complexos. Ex.: `-2+i, -2-i, -10`.")

    with st.expander("Como resolver a lista usando os modos genéricos"):
        st.markdown(
            """
            **Questões com sistema em espaço de estados:** use **Sistema A, B, C** e digite as matrizes do enunciado.

            **Questões com função de transferência:** use **Função de transferência** e digite os coeficientes de `N(s)` e `D(s)`.

            Exemplos da lista:
            ```text
            Sistema 1
            A = -4 3 0; -1 -4 -1; 0 0 -2
            B = 0; 0; 3
            C = 1 0 0

            Sistema 2
            A = -5 1 0; 2 7 -1; 0 -3 6
            B = 0; 0; 1
            C = 1 -2 3

            Questão 4
            Numerador: 3 4 -2
            Denominador: 1 3 7 5
            ```
            """
        )

report = Report()

try:
    if modo == "Sistema A, B, C":
        c1, c2 = st.columns([1, 1])
        with c1:
            A_txt = st.text_area("Matriz A", "-4 3 0; -1 -4 -1; 0 0 -2", height=90)
            B_txt = st.text_area("Matriz B", "0; 0; 3", height=90)
            C_txt = st.text_area("Matriz C", "1 0 0", height=70)
        with c2:
            st.markdown("**Formato aceito**")
            st.code("A = -4 3 0; -1 -4 -1; 0 0 -2\nB = 0; 0; 3\nC = 1 0 0")
            do_k = st.checkbox("Projetar K", value=True)
            poles_k_txt = st.text_input("Polos desejados para K", "-2+i, -2-i, -10")
            do_l = st.checkbox("Projetar L", value=True)
            poles_l_txt = st.text_input("Polos desejados para L", "-1+i, -1-i, -10")

        if st.button("Resolver sistema", type="primary"):
            A = parse_matrix(A_txt)
            B = parse_matrix(B_txt)
            C = parse_matrix(C_txt)
            render_analysis(A, B, C, "Resolução do sistema informado", report)
            if do_k:
                render_K(A, B, parse_poles(poles_k_txt), convention, report)
            if do_l:
                render_L(A, C, parse_poles(poles_l_txt), report)

    elif modo == "Função de transferência":
        c1, c2 = st.columns([1, 1])
        with c1:
            num_txt = st.text_input("Coeficientes do numerador N(s)", "3 4 -2")
            den_txt = st.text_input("Coeficientes do denominador D(s)", "1 3 7 5")
        with c2:
            st.markdown("**Exemplo**")
            st.latex(r"G(s)=\frac{3s^2+4s-2}{s^3+3s^2+7s+5}")
            st.code("Numerador: 3 4 -2\nDenominador: 1 3 7 5")

        do_analysis = st.checkbox("Depois de obter A, B e C, fazer análise completa", value=True)
        do_k = st.checkbox("Projetar K", value=True)
        poles_k_txt = st.text_input("Polos desejados para K", "-4, -4, -5")
        do_l = st.checkbox("Projetar L", value=True)
        poles_l_txt = st.text_input("Polos desejados para L", "-1, -1, -2")

        if st.button("Resolver função de transferência", type="primary"):
            A, B, C, _ = render_transfer_function(parse_coeffs(num_txt), parse_coeffs(den_txt), report)
            if do_analysis:
                render_analysis(A, B, C, "Análise da realização obtida", report)
            if do_k:
                render_K(A, B, parse_poles(poles_k_txt), convention, report)
            if do_l:
                render_L(A, C, parse_poles(poles_l_txt), report)

except Exception as exc:
    text_box(f"Erro ao processar a entrada: <b>{exc}</b>", "bad")

if report.lines:
    st.sidebar.download_button(
        "Baixar resolução em Markdown",
        data=report.text().encode("utf-8"),
        file_name="resolucao_detalhada_sistemas_controle.md",
        mime="text/markdown",
    )
