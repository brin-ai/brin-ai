"""
Gera os graficos de analise por snapshot do BrinAI agentico.

Uso:
    python notebooks/gen_baseline_charts.py [agents_results_metrics.csv] [pasta_saida]

Padrao: le "output/agents_results_metrics.csv" a partir da raiz do repo e
escreve PNG + PDF em "./figures".

Requer apenas pandas e matplotlib (`pip install pandas matplotlib`).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

plt = None
BoundaryNorm = None
ListedColormap = None
Patch = None


# --------------------------------------------------------------------------
# 1. Carregamento e categorizacao (5 categorias, ordem = severidade)
# --------------------------------------------------------------------------

DEFAULT_CSV_CANDIDATES = (
    Path("output/agents_results_metrics.csv"),
    Path("../output/agents_results_metrics.csv"),
)
LANG_ORDER = ["java", "nodejs", "ruby"]
RAG_ORDER = ["rag_off", "rag_on"]
RAG_LABELS = {
    "rag_off": "RAG off",
    "rag_on": "RAG on",
}

# Paleta categorica: cada uma das 5 causas de resultado recebe um matiz bem
# distinto (nao um degrade vermelho->vermelho), para que "nunca rodou" e
# "rodou e a infra quebrou" nao se confundam visualmente. A severidade real
# (rodou e falhou -> rodou parcial -> passou tudo) ainda usa a rampa
# vermelho/amber/verde do "status palette", que e a parte em que um degrade
# faz sentido (mede grau de sucesso, nao tipo de causa).
COLORS = {
    0: "#a8a4a4",  # llm_output_failure  - o LLM nao produziu um arquivo valido
    1: "#585858",  # execution_infra_failure - rodou, mas timeout/infra do harness
    2: "#d03b3b",  # ran_zero_pass - rodou, todos os steps do cenario falharam
    3: "#fab219",  # ran_partial_pass - rodou, parte dos steps passou
    4: "#0ca30c",  # all_passed - cenario aprovado integralmente
}
LABELS = {
    0: "Falha do LLM (sem codigo executavel)",
    1: "Falha de execucao/infra (timeout, harness)",
    2: "Executou, 0 steps aprovados",
    3: "Executou, parte dos steps aprovados",
    4: "Todos os steps/cenario aprovados",
}
LANG_COLORS = {"java": "#5a3fa0", "nodejs": "#1f6f78", "ruby": "#8a5a2b"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Gera graficos BrinAI comparando rag_off vs rag_on por snapshot.",
    )
    parser.add_argument(
        "csv_path",
        nargs="?",
        type=Path,
        help="CSV de metricas agenticas. Padrao: output/agents_results_metrics.csv.",
    )
    parser.add_argument(
        "out_dir",
        nargs="?",
        type=Path,
        default=Path("figures"),
        help="Pasta de saida para PNG/PDF. Padrao: figures.",
    )
    return parser.parse_args()


def resolve_csv_path(path_arg: Path | None) -> Path:
    if path_arg is not None:
        return path_arg
    for candidate in DEFAULT_CSV_CANDIDATES:
        if candidate.exists():
            return candidate
    return DEFAULT_CSV_CANDIDATES[0]


def read_csv_auto(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"CSV nao encontrado: {path}")

    with path.open(encoding="utf-8-sig", errors="replace") as fh:
        header = fh.readline()
    if header.count(";") > header.count(","):
        return pd.read_csv(path, sep=";", decimal=",", encoding="utf-8-sig")
    return pd.read_csv(path, encoding="utf-8-sig")


def ordered_values(series: pd.Series, preferred_order: list[str]) -> list[str]:
    values = [str(v) for v in series.dropna().unique()]
    ordered = [v for v in preferred_order if v in values]
    ordered.extend(sorted(v for v in values if v not in ordered))
    return ordered


def pretty_rag_mode(value: str) -> str:
    return RAG_LABELS.get(value, value.replace("_", " "))


def short_model_name(model: str) -> str:
    return str(model).split("/")[-1]


def format_model_prompt(df: pd.DataFrame) -> str:
    models = ordered_values(df["model"], [])
    prompts = ordered_values(df["prompt_type"], [])

    if len(models) == 1 and len(prompts) == 1:
        return f"{short_model_name(models[0])} - {prompts[0]}"
    if len(models) == 1:
        return f"{short_model_name(models[0])} - {len(prompts)} prompts"
    if len(prompts) == 1:
        return f"{len(models)} modelos - {prompts[0]}"
    return f"{len(models)} modelos - {len(prompts)} prompts"


def classify(row: pd.Series) -> int:
    err = row.get("execution_error")
    cat = row.get("execution_category")
    err = None if pd.isna(err) else str(err)
    cat = None if pd.isna(cat) else str(cat)

    if err in {
        "no_code_generated",
        "llm_output_truncated",
        "llm_no_code_extracted",
        "llm_client_timeout",
        "llm_upstream_timeout",
        "llm_provider_unavailable",
    }:
        return 0
    if cat in ("infrastructure_failure", "harness_failure"):
        return 1
    if cat == "model_failure":
        steps_passed = pd.to_numeric(row.get("steps_passed"), errors="coerce")
        return 3 if pd.notna(steps_passed) and steps_passed > 0 else 2
    if cat == "success":
        return 4
    return -1


def load_metrics(path: Path) -> pd.DataFrame:
    df = read_csv_auto(path)

    if "rag_mode" not in df.columns and "rag_enabled" in df.columns:
        rag_enabled = df["rag_enabled"].astype(str).str.lower().isin({"true", "1", "yes"})
        df["rag_mode"] = np.where(rag_enabled, "rag_on", "rag_off")

    required = {
        "snapshot",
        "language",
        "model",
        "prompt_type",
        "execution_error",
        "execution_category",
        "steps_passed",
        "rag_mode",
    }
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"CSV {path} nao tem as colunas obrigatorias: {', '.join(missing)}")

    df["bucket"] = df.apply(classify, axis=1)
    uncategorized = df[df["bucket"] < 0]
    if not uncategorized.empty:
        examples = uncategorized[["snapshot", "execution_error", "execution_category"]].head(5)
        raise ValueError(f"Linha nao categorizada encontrada em {path}:\n{examples.to_string(index=False)}")

    if "config" not in df.columns:
        df["config"] = df["model"].map(short_model_name) + " - " + df["prompt_type"].astype(str)

    return df


# --------------------------------------------------------------------------
# 2. Helpers visuais compartilhados pelos heatmaps
# --------------------------------------------------------------------------

def ensure_matplotlib() -> None:
    global BoundaryNorm, ListedColormap, Patch, plt
    if plt is not None:
        return

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as pyplot
        from matplotlib.colors import BoundaryNorm as boundary_norm
        from matplotlib.colors import ListedColormap as listed_colormap
        from matplotlib.patches import Patch as patch
    except ModuleNotFoundError as exc:
        raise SystemExit(
            "Dependencia ausente: matplotlib. Instale com `pip install matplotlib` "
            "para gerar os graficos."
        ) from exc

    plt = pyplot
    BoundaryNorm = boundary_norm
    ListedColormap = listed_colormap
    Patch = patch


def status_cmap_norm() -> tuple[object, object]:
    # BoundaryNorm exige len(boundaries) == ncolors + 1. A cor extra e so para
    # o sentinela -1 (celula ausente).
    missing_color = "#e5e2da"
    cmap = ListedColormap([missing_color] + [COLORS[k] for k in range(5)])
    norm = BoundaryNorm([-1.5, -0.5, 0.5, 1.5, 2.5, 3.5, 4.5], cmap.N)
    return cmap, norm


def snapshot_languages(*frames: pd.DataFrame) -> pd.Series:
    pieces = []
    for df in frames:
        if df is not None and not df.empty:
            pieces.append(df.drop_duplicates("snapshot").set_index("snapshot")["language"])
    if not pieces:
        return pd.Series(dtype=str)
    return pd.concat(pieces).groupby(level=0).first()


def order_snapshots(lang_by_snap: pd.Series, success_by_snap: pd.Series) -> list[str]:
    snap_order: list[str] = []
    for lang in LANG_ORDER:
        snaps = lang_by_snap[lang_by_snap == lang].index
        snaps = sorted(snaps, key=lambda s: (-success_by_snap.get(s, 0), str(s)))
        snap_order.extend(snaps)

    known = set(snap_order)
    leftovers = [s for s in lang_by_snap.index if s not in known]
    snap_order.extend(sorted(leftovers, key=lambda s: (-success_by_snap.get(s, 0), str(s))))
    return snap_order


def draw_snapshot_heatmap(
    matrix: np.ndarray,
    row_labels: list[str],
    lang_by_snap: pd.Series,
    snap_order: list[str],
    title: str,
    xlabel: str,
    output_stem: str,
    out_dir: Path,
) -> None:
    ensure_matplotlib()

    n_snap = len(snap_order)
    n_rows = len(row_labels)
    cmap, norm = status_cmap_norm()

    fig_height = max(4.8, 2.7 + 0.72 * n_rows)
    fig = plt.figure(figsize=(26, fig_height), dpi=200)
    gs = fig.add_gridspec(3, 1, height_ratios=[0.4, max(1.8, n_rows), 1.6], hspace=0.06)

    ax_lang = fig.add_subplot(gs[0])
    lang_indices = [
        LANG_ORDER.index(lang_by_snap[s]) if lang_by_snap[s] in LANG_ORDER else len(LANG_ORDER)
        for s in snap_order
    ]
    lang_row = np.array([lang_indices])
    fallback_color = "#b8b8b8"
    lang_cmap = ListedColormap([LANG_COLORS[l] for l in LANG_ORDER] + [fallback_color])
    lang_norm = BoundaryNorm(
        np.arange(-0.5, len(LANG_ORDER) + 1.5, 1),
        lang_cmap.N,
    )
    ax_lang.imshow(lang_row, aspect="auto", cmap=lang_cmap, norm=lang_norm, interpolation="none")
    ax_lang.set_yticks([])
    ax_lang.set_xticks([])
    for spine in ax_lang.spines.values():
        spine.set_visible(False)
    ax_lang.set_title(title, fontsize=13, loc="left", pad=10)

    ax = fig.add_subplot(gs[1], sharex=ax_lang)
    ax.imshow(matrix, aspect="auto", cmap=cmap, norm=norm, interpolation="none")
    ax.set_yticks(range(n_rows))
    ax.set_yticklabels(row_labels, fontsize=9.5)
    ax.set_xticks([])
    ax.set_xlim(-0.5, n_snap - 0.5)
    ax.set_xlabel(xlabel, fontsize=10)

    for i in range(1, n_rows):
        ax.axhline(i - 0.5, color="white", linewidth=0.9, zorder=3)
    ax.axhline(-0.5, color="white", linewidth=1.2, zorder=3)
    ax.axhline(n_rows - 0.5, color="white", linewidth=1.2, zorder=3)

    boundary = 0
    for lang in LANG_ORDER:
        count = int((lang_by_snap.loc[snap_order] == lang).sum())
        boundary += count
        if boundary < n_snap:
            ax.axvline(boundary - 0.5, color="#1a1a1a", linewidth=1.8, zorder=3)
    for spine in ax.spines.values():
        spine.set_visible(False)

    ax_leg = fig.add_subplot(gs[2])
    ax_leg.axis("off")
    handles = [Patch(facecolor=COLORS[k], label=LABELS[k]) for k in range(5)]
    lang_handles = [Patch(facecolor=LANG_COLORS[l], label=l) for l in LANG_ORDER]
    leg1 = ax_leg.legend(
        handles=handles,
        loc="upper left",
        ncol=5,
        frameon=False,
        fontsize=9.5,
        bbox_to_anchor=(0.0, 1.0),
        title="Resultado da execucao",
    )
    ax_leg.add_artist(leg1)
    ax_leg.legend(
        handles=lang_handles,
        loc="upper left",
        ncol=3,
        frameon=False,
        fontsize=9.5,
        bbox_to_anchor=(0.0, 0.35),
        title="Linguagem do snapshot",
    )

    fig.savefig(out_dir / f"{output_stem}.png", bbox_inches="tight")
    fig.savefig(out_dir / f"{output_stem}.pdf", bbox_inches="tight")
    plt.close(fig)


# --------------------------------------------------------------------------
# 3. Figura 1 - heatmap por snapshot (RAG off vs RAG on)
# --------------------------------------------------------------------------

def fig_heatmap(df: pd.DataFrame, out_dir: Path) -> None:
    rag_modes = ordered_values(df["rag_mode"], RAG_ORDER)
    row_labels = [pretty_rag_mode(mode) for mode in rag_modes]

    success_by_snap = df[df["bucket"] == 4].groupby("snapshot").size()
    lang_by_snap = snapshot_languages(df)
    snap_order = order_snapshots(lang_by_snap, success_by_snap)

    matrix = np.full((len(rag_modes), len(snap_order)), -1, dtype=int)
    lookup = df.groupby(["rag_mode", "snapshot"])["bucket"].max()
    for i, mode in enumerate(rag_modes):
        for j, snap in enumerate(snap_order):
            matrix[i, j] = int(lookup.get((mode, snap), -1))

    n_snap = len(snap_order)
    title = (
        f"BrinAI - {n_snap} snapshots x {len(rag_modes)} modos RAG "
        f"({format_model_prompt(df)}) - resultado por execucao"
    )
    xlabel = (
        "Snapshots do GWT-Light no contexto BrinAI, agrupados por linguagem "
        f"e ordenados por numero de aprovacoes totais (n={n_snap})"
    )
    draw_snapshot_heatmap(
        matrix=matrix,
        row_labels=row_labels,
        lang_by_snap=lang_by_snap,
        snap_order=snap_order,
        title=title,
        xlabel=xlabel,
        output_stem="brinai_rag_snapshot_heatmap",
        out_dir=out_dir,
    )


# --------------------------------------------------------------------------
# 4. Figura 2 - distribuicao de "dificuldade" por snapshot (0..2 sucessos)
# --------------------------------------------------------------------------

def fig_difficulty(df: pd.DataFrame, out_dir: Path) -> None:
    ensure_matplotlib()

    rag_modes = ordered_values(df["rag_mode"], RAG_ORDER)
    n_configs = len(rag_modes)

    success_count = df[df["bucket"] == 4].groupby("snapshot").size()
    all_snaps = df["snapshot"].unique()
    counts = pd.Series(0, index=all_snaps)
    counts.update(success_count)
    dist = counts.value_counts().reindex(range(n_configs + 1), fill_value=0).sort_index()

    base_ramp = ["#f4efe3", "#cfe3b8", "#a6d187", "#79bb5c", "#4aa53a", "#268a22", "#0ca30c"]
    if n_configs <= 6:
        color_positions = np.linspace(0, len(base_ramp) - 1, n_configs + 1).round().astype(int)
        green_ramp = [base_ramp[i] for i in color_positions]
    else:
        green_ramp = [plt.get_cmap("Greens")(0.18 + 0.72 * i / n_configs) for i in range(n_configs + 1)]

    fig, ax = plt.subplots(figsize=(8, 5), dpi=200)
    bars = ax.bar(dist.index, dist.values, color=green_ramp, edgecolor="white", linewidth=1.5, width=0.7)
    for rect, v in zip(bars, dist.values):
        if v > 0:
            ax.text(
                rect.get_x() + rect.get_width() / 2,
                v + max(1.0, dist.max() * 0.025),
                str(int(v)),
                ha="center",
                va="bottom",
                fontsize=10,
                color="#3a3a38",
            )
    ax.set_xlabel(f"No. de modos RAG (de {n_configs}) em que o snapshot foi 100% aprovado")
    ax.set_ylabel("No. de snapshots do GWT-Light")
    ax.set_title(
        "Robustez por snapshot no BrinAI: quantas execucoes RAG\n"
        "aprovaram integralmente o mesmo snapshot"
    )
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_xticks(range(n_configs + 1))
    ax.set_ylim(0, max(dist.max() * 1.12, 1))
    ax.grid(axis="y", color="#e5e2da", linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(out_dir / "brinai_rag_difficulty_histogram.png", bbox_inches="tight")
    fig.savefig(out_dir / "brinai_rag_difficulty_histogram.pdf", bbox_inches="tight")
    plt.close(fig)


# --------------------------------------------------------------------------
# 5. Figura 3 - composicao percentual por modo RAG
# --------------------------------------------------------------------------

def fig_breakdown(df: pd.DataFrame, out_dir: Path) -> None:
    rag_modes = ordered_values(df["rag_mode"], RAG_ORDER)
    labels = [pretty_rag_mode(mode) for mode in rag_modes]

    props = []
    for mode in rag_modes:
        sub = df[df["rag_mode"] == mode]
        counts = sub["bucket"].value_counts().reindex(range(5), fill_value=0)
        props.append(counts / counts.sum() * 100)
    props_df = pd.DataFrame(props, index=labels)

    fig_width = max(6.5, 2.2 * len(labels) + 4.5)
    fig, ax = plt.subplots(figsize=(fig_width, 5.5), dpi=200)
    bottom = np.zeros(len(labels))
    for k in range(5):
        vals = props_df[k].values
        ax.bar(
            labels,
            vals,
            bottom=bottom,
            color=COLORS[k],
            label=LABELS[k],
            edgecolor="white",
            linewidth=1.2,
            width=0.55,
        )
        for x, (v, b) in enumerate(zip(vals, bottom)):
            if v > 4:
                ax.text(
                    x,
                    b + v / 2,
                    f"{v:.0f}%",
                    ha="center",
                    va="center",
                    fontsize=8.5,
                    color="white" if k in (0, 1, 4) else "#3a3a38",
                )
        bottom += vals

    ax.set_ylabel("% das execucoes em cada modo RAG")
    ax.set_ylim(0, 100)
    ax.set_title("Composicao de resultados por modo RAG no BrinAI")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2, frameon=False, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(out_dir / "brinai_rag_breakdown.png", bbox_inches="tight")
    fig.savefig(out_dir / "brinai_rag_breakdown.pdf", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    csv_path = resolve_csv_path(args.csv_path)
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    df = load_metrics(csv_path)
    fig_heatmap(df, out_dir)
    fig_difficulty(df, out_dir)
    fig_breakdown(df, out_dir)

    print(f"Figuras salvas em: {out_dir.resolve()}")


if __name__ == "__main__":
    main()
