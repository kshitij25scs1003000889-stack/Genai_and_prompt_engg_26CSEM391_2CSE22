"""Module 4 (Member 4): Interactive Multi-Tab Streamlit Decision Dashboard (`app.py`).

Run locally in Firefox via:
    streamlit run app.py

Features:
- Tab 1 (Manual 23-Feature Entry): Interactive form pre-populated with any of the 30 held-out
  Test borrowers (or custom manual entry) feeding directly into `score_borrower(row)`.
- Tab 2 (PDF / Statement Upload & Human-in-the-Loop Confirmation): Select any of the 30
  synthetic 6-month PDF statements (or upload a custom PDF/image), extract via
  `extract_statement_via_gemini()` (with SHA-256 disk caching + zero-cost offline fallback),
  inspect/edit the 23 extracted values in an **Editable Confirmation Form**, and click
  *"Confirm & Score Borrower"* to run the exact same `score_borrower(row)` pipeline.
- Tab 3 (Model Card, Ablation Study & Fairness Audit Explorer): Displays the 9-run M3 ablation
  table, M2 cluster persona profiles, calibration reliability plot, global TreeSHAP plot, and
  Option 2 Demographic Fairness Audit.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from src.config import (
    M1_PDF_MANIFEST_PARQUET,
    M1_SYNTHETIC_PDF_DIR,
    M2_PLOTS_DIR,
    M3_PLOTS_DIR,
    RAW_23_COLS,
)
from src.m2_clustering.cluster_engine import CLUSTER_METRICS_JSON
from src.m3_classifier.ablation_trainer import ABLATION_RESULTS_JSON
from src.m3_classifier.explainability import SHAP_SUMMARY_JSON
from src.m3_classifier.fairness_audit import FAIRNESS_REPORT_JSON
from src.m4_extractor_ui.benchmark import BENCHMARK_RESULTS_JSON
from src.m4_extractor_ui.deterministic_mapper import map_statement_to_canonical_row
from src.m4_extractor_ui.gemini_extractor import extract_statement_via_gemini
from src.m4_extractor_ui.inference_pipeline import (
    load_inference_artifacts_bundle,
    score_borrower,
)
from src.schemas import CanonicalBorrowerRow


@st.cache_resource(show_spinner="Loading trained M2/M3 models & SHAP background...")
def get_cached_artifacts_bundle() -> dict[str, Any]:
    """Load trained scalers, clusterers, calibrated booster, and 200-row SHAP background once."""
    return load_inference_artifacts_bundle()


@st.cache_data(show_spinner=False)
def get_cached_test_manifest() -> pd.DataFrame | None:
    """Load M1's 30 held-out Test set PDF ground-truth manifest for one-click demo selection."""
    if M1_PDF_MANIFEST_PARQUET.exists():
        return pd.read_parquet(M1_PDF_MANIFEST_PARQUET)
    return None


def render_borrower_input_editor(
    default_values: dict[str, Any],
    form_key_prefix: str,
    submit_button_label: str,
) -> dict[str, Any] | None:
    """Render an interactive 23-feature borrower editor form (used by BOTH Manual Entry and
    the Post-Extraction Confirmation step so both routes feed identical validated values into
    `score_borrower(row)`).
    """
    with st.form(key=f"{form_key_prefix}_form"):
        st.markdown("#### 1. Credit Limit & Borrower Profile Metadata")
        c1, c2, c3, c4, c5 = st.columns(5)
        limit_bal = c1.number_input(
            "LIMIT_BAL (NT$)",
            min_value=1000.0,
            max_value=5000000.0,
            value=float(default_values.get("LIMIT_BAL", 100000.0)),
            step=10000.0,
            key=f"{form_key_prefix}_limit",
        )
        sex = c2.selectbox(
            "SEX (Excluded in Option 2)",
            options=[1, 2],
            index=0 if int(default_values.get("SEX", 2)) == 1 else 1,
            format_func=lambda x: "1 (Male)" if x == 1 else "2 (Female)",
            key=f"{form_key_prefix}_sex",
        )
        edu_opts = [1, 2, 3, 4]
        edu_default = int(default_values.get("EDUCATION", 2))
        edu = c3.selectbox(
            "EDUCATION",
            options=edu_opts,
            index=edu_opts.index(edu_default) if edu_default in edu_opts else 1,
            format_func=lambda x: {
                1: "1 (Graduate School)",
                2: "2 (University)",
                3: "3 (High School)",
                4: "4 (Others)",
            }[x],
            key=f"{form_key_prefix}_edu",
        )
        mar_opts = [1, 2, 3]
        mar_default = int(default_values.get("MARRIAGE", 2))
        marriage = c4.selectbox(
            "MARRIAGE (Excluded in Option 2)",
            options=mar_opts,
            index=mar_opts.index(mar_default) if mar_default in mar_opts else 1,
            format_func=lambda x: {1: "1 (Married)", 2: "2 (Single)", 3: "3 (Others)"}[x],
            key=f"{form_key_prefix}_mar",
        )
        age = c5.number_input(
            "AGE (Years)",
            min_value=18,
            max_value=100,
            value=int(default_values.get("AGE", 30)),
            step=1,
            key=f"{form_key_prefix}_age",
        )

        st.markdown(
            "#### 2. 6-Month Repayment Status, Billed Amounts & Payments "
            "*(Index 1 = Sep 2005 [Newest] → Index 6 = Apr 2005 [Oldest])*"
        )
        month_names = [
            (1, "Sep 2005 (Newest)"),
            (2, "Aug 2005"),
            (3, "Jul 2005"),
            (4, "Jun 2005"),
            (5, "May 2005"),
            (6, "Apr 2005 (Oldest)"),
        ]
        pay_vals: dict[str, int] = {}
        bill_vals: dict[str, float] = {}
        pay_amt_vals: dict[str, float] = {}

        m_cols = st.columns(6)
        for idx_col, (k, m_label) in enumerate(month_names):
            with m_cols[idx_col]:
                st.markdown(f"**M{k}: {m_label}**")
                pay_vals[f"PAY_{k}"] = int(
                    st.number_input(
                        f"PAY_{k} (-2..8)",
                        min_value=-2,
                        max_value=9,
                        value=int(default_values.get(f"PAY_{k}", 0)),
                        step=1,
                        key=f"{form_key_prefix}_pay_{k}",
                    )
                )
                bill_vals[f"BILL_AMT{k}"] = float(
                    st.number_input(
                        f"BILL_AMT{k} (NT$)",
                        min_value=-500000.0,
                        max_value=5000000.0,
                        value=float(default_values.get(f"BILL_AMT{k}", 0.0)),
                        step=1000.0,
                        key=f"{form_key_prefix}_bill_{k}",
                    )
                )
                pay_amt_vals[f"PAY_AMT{k}"] = float(
                    st.number_input(
                        f"PAY_AMT{k} (NT$)",
                        min_value=0.0,
                        max_value=5000000.0,
                        value=max(0.0, float(default_values.get(f"PAY_AMT{k}", 0.0))),
                        step=1000.0,
                        key=f"{form_key_prefix}_payamt_{k}",
                    )
                )

        submitted = st.form_submit_button(submit_button_label, type="primary")
        if not submitted:
            return None

        return {
            "LIMIT_BAL": float(limit_bal),
            "SEX": int(sex),
            "EDUCATION": int(edu),
            "MARRIAGE": int(marriage),
            "AGE": int(age),
            **pay_vals,
            **bill_vals,
            **pay_amt_vals,
        }


def render_scoring_results_panel(result: dict[str, Any]) -> None:
    """Display the Borrower Cluster Persona, Calibrated Default Risk Gauge, M1 Trajectory
    Table, and Local TreeSHAP Waterfall Plot (in Additive Log-Odds Space).
    """
    m2 = result["m2_cluster_assignment"]
    m3 = result["m3_calibrated_risk"]
    shap_info = result["m3_local_treeshap_log_odds"]

    st.markdown("### Decision Engine Output (100% Classical ML Core)")
    col_risk, col_persona, col_meta = st.columns([1.2, 1.3, 1.1])

    prob_pct = m3["calibrated_default_probability"] * 100.0
    thresh_pct = m3["optimal_decision_threshold"] * 100.0

    with col_risk:
        st.metric(
            label="Calibrated Default Probability (Next Month)",
            value=f"{prob_pct:.2f}%",
            delta=f"{prob_pct - thresh_pct:+.2f}% vs Decision Threshold ({thresh_pct:.1f}%)",
            delta_color="inverse",
        )
        st.markdown(
            f"**Decision Band**: <span style='color:{m3['risk_band_hex_color']};font-weight:700;'>"
            f"{m3['risk_band_label']}</span>",
            unsafe_allow_html=True,
        )
        st.progress(min(max(float(m3["calibrated_default_probability"]), 0.0), 1.0))

    with col_persona:
        st.metric(
            label="Assigned Behavioural Cluster Persona (M2)",
            value=f"Cluster {m2['cluster_id']}: {m2['persona_name']}",
        )
        st.caption(
            f"**Persona Tier**: {m2['persona_risk_tier']} | "
            f"**Cluster Train Default Rate**: {m2['cluster_train_default_rate'] * 100:.1f}%  \n"
            f"{m2['persona_summary']}"
        )

    with col_meta:
        st.markdown("**Model & Calibration Audit**")
        st.write(f"- **Raw Log-Odds Margin ($z$)**: `{m3['raw_log_odds_margin']:+.4f}`")
        st.write(f"- **Calibration Method**: `{m3['calibration_method']}`")
        st.write(f"- **SHAP Additivity Error**: `{shap_info['additivity_error']:.2e}`")
        st.write(f"- **Fairness Policy**: `{m3['fairness_policy']}`")

    # Local TreeSHAP Waterfall / Bar Chart in Log-Odds Space
    st.markdown(
        "#### Local TreeSHAP Explanation — *Additive Log-Odds Contributions (Prior to Monotonic Calibration)*"
    )
    st.caption(
        f"Base Expected Log-Odds = `{shap_info['base_value_log_odds']:+.4f}` | "
        f"Summed Borrower Log-Odds Margin ($z$) = `{shap_info['raw_margin_log_odds']:+.4f}` "
        f"(Positive red bars push default risk UP; negative blue bars push default risk DOWN)."
    )

    drivers = shap_info["top_k_drivers"][::-1]
    labels = [f"{d['feature']} = {d['feature_value']}" for d in drivers]
    vals = [float(d["shap_log_odds"]) for d in drivers]
    bar_colors = ["#DC2626" if v >= 0 else "#2563EB" for v in vals]

    fig, ax = plt.subplots(figsize=(8.8, 4.2), dpi=140)
    bars = ax.barh(labels, vals, color=bar_colors, alpha=0.88)
    ax.axvline(0.0, color="#334155", linewidth=1.0, linestyle="--")
    max_abs = max([abs(v) for v in vals] + [0.05])
    ax.set_xlim(-max_abs * 1.25, max_abs * 1.25)
    for bar, v in zip(bars, vals):
        offset = max_abs * 0.02 * (1 if v >= 0 else -1)
        ax.text(
            v + offset,
            bar.get_y() + bar.get_height() / 2.0,
            f"{v:+.4f}",
            va="center",
            ha="left" if v >= 0 else "right",
            fontsize=8.5,
        )
    ax.set_xlabel("Additive TreeSHAP Contribution (Log-Odds Units)")
    ax.set_title("Top 10 Local Feature Drivers for This Borrower (Base Booster TreeSHAP)", fontsize=10.5, fontweight="bold")
    ax.grid(True, axis="x", linestyle=":", alpha=0.4)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    with st.expander("View M1 Engineered 6-Month Trajectory Features & M2 Soft Cluster Probabilities"):
        c_m1, c_m2 = st.columns(2)
        c_m1.markdown("**M1 Engineered Behavioural Features (11 Cols)**")
        c_m1.dataframe(
            pd.DataFrame(
                list(result["m1_engineered_11_features"].items()),
                columns=["Trajectory Feature", "Computed Value"],
            ),
            use_container_width=True,
        )
        c_m2.markdown("**M2 Soft Cluster Membership Probabilities**")
        c_m2.dataframe(
            pd.DataFrame(
                list(m2["soft_cluster_probabilities"].items()),
                columns=["Cluster Probability Column", "Probability"],
            ),
            use_container_width=True,
        )


def main() -> None:
    st.set_page_config(
        page_title="Loan Repayment Behaviour Analysis (AIML #39)",
        layout="wide",
    )
    st.title("Loan Repayment Behaviour Analysis & Default Risk Decision Dashboard")
    st.caption(
        "IBM AIML Project #39 | 100% Classical ML Core (RobustScaler + K-Means Personas + "
        "Calibrated GBDT + Log-Odds TreeSHAP) | Scoped Gemini 2.5 Flash Statement Extractor"
    )

    bundle = get_cached_artifacts_bundle()
    manifest_df = get_cached_test_manifest()

    tab_manual, tab_pdf, tab_audit = st.tabs(
        [
            "1. Manual 23-Feature Entry",
            "2. PDF Statement Upload & Confirmation",
            "3. Ablation Study, Personas & Fairness Audit",
        ]
    )

    # -----------------------------------------------------------------------
    # TAB 1: Manual 23-Feature Entry
    # -----------------------------------------------------------------------
    with tab_manual:
        st.subheader("Route A: Manual Borrower Feature Entry")
        default_manual_row: dict[str, Any] = {col: 0 for col in RAW_23_COLS}
        default_manual_row.update(
            {"LIMIT_BAL": 120000.0, "SEX": 2, "EDUCATION": 2, "MARRIAGE": 2, "AGE": 31}
        )

        if manifest_df is not None and len(manifest_df) > 0:
            selected_idx = st.selectbox(
                "Pre-fill from a Held-Out Test Borrower (Optional Quick Preset):",
                options=list(range(len(manifest_df))),
                format_func=lambda i: (
                    f"Test Borrower ID {int(manifest_df.iloc[i]['ID'])} "
                    f"(LIMIT_BAL=NT${manifest_df.iloc[i]['LIMIT_BAL']:,.0f}, "
                    f"PAY_1={int(manifest_df.iloc[i]['PAY_1'])})"
                ),
                key="manual_preset_select",
            )
            default_manual_row = {
                col: manifest_df.iloc[selected_idx][col] for col in RAW_23_COLS
            }

        manual_submitted_dict = render_borrower_input_editor(
            default_values=default_manual_row,
            form_key_prefix="manual_route",
            submit_button_label="Score Borrower (Manual Entry Route)",
        )
        if manual_submitted_dict is not None:
            validated = CanonicalBorrowerRow(**manual_submitted_dict)
            res = score_borrower(validated, artifacts_bundle=bundle)
            render_scoring_results_panel(res)

    # -----------------------------------------------------------------------
    # TAB 2: PDF Statement Upload & Human-in-the-Loop Editable Confirmation
    # -----------------------------------------------------------------------
    with tab_pdf:
        st.subheader("Route B: 6-Month Credit Card Statement PDF Extraction & Confirmation")
        st.info(
            "**Strict GenAI Boundary**: Gemini (`gemini-2.5-flash`, `temperature=0.0`, Pydantic schema) "
            "extracts ONLY the printed statement table fields (with SHA-256 disk caching and automatic "
            "offline fallback). Review or edit the 23 mapped fields below before running `score_borrower(row)`."
        )

        col_src1, col_src2 = st.columns(2)
        with col_src1:
            uploaded_file = st.file_uploader(
                "Upload a 6-Month Credit Card Statement PDF",
                type=["pdf"],
                key="pdf_uploader",
            )
        with col_src2:
            demo_pdf_name: str | None = None
            if manifest_df is not None and len(manifest_df) > 0:
                demo_pdf_name = st.selectbox(
                    "Or Select One of M1's 30 Held-Out Test Statement PDFs:",
                    options=manifest_df["pdf_filename"].tolist(),
                    key="demo_pdf_select",
                )

        if st.button("Step 1: Extract Statement into Editable Confirmation Table"):
            pdf_bytes: bytes | None = None
            source_label = ""
            if uploaded_file is not None:
                pdf_bytes = uploaded_file.read()
                source_label = uploaded_file.name
            elif demo_pdf_name is not None:
                demo_path = M1_SYNTHETIC_PDF_DIR / demo_pdf_name
                if demo_path.exists():
                    pdf_bytes = demo_path.read_bytes()
                    source_label = demo_pdf_name

            if pdf_bytes is not None:
                stmt, mode_used = extract_statement_via_gemini(
                    file_bytes=pdf_bytes,
                    mime_type="application/pdf",
                    use_cache=True,
                )
                mapped_row = map_statement_to_canonical_row(stmt)
                st.session_state["extracted_canonical_dict"] = mapped_row.to_ordered_dict()
                st.session_state["extraction_meta"] = {
                    "source_file": source_label,
                    "mode_used": mode_used,
                    "account_id": stmt.account_id,
                }

        if "extracted_canonical_dict" in st.session_state:
            meta_info = st.session_state.get("extraction_meta", {})
            st.success(
                f"Extracted `{meta_info.get('source_file')}` via mode: "
                f"**`{meta_info.get('mode_used')}`**. "
                "Verify or edit any field in the Human-in-the-Loop Confirmation Table below, then click Score:"
            )
            confirmed_dict = render_borrower_input_editor(
                default_values=st.session_state["extracted_canonical_dict"],
                form_key_prefix="pdf_confirm_route",
                submit_button_label="Step 2: Confirm Extracted Values & Score Borrower",
            )
            if confirmed_dict is not None:
                validated_pdf_row = CanonicalBorrowerRow(**confirmed_dict)
                pdf_res = score_borrower(validated_pdf_row, artifacts_bundle=bundle)
                render_scoring_results_panel(pdf_res)

    # -----------------------------------------------------------------------
    # TAB 3: Ablation Study, Personas & Fairness Audit Explorer
    # -----------------------------------------------------------------------
    with tab_audit:
        st.subheader("Offline Evaluation Artifacts, Ablation Study & Fairness Audit")
        if ABLATION_RESULTS_JSON.exists():
            ab_data = json.loads(ABLATION_RESULTS_JSON.read_text(encoding="utf-8"))
            rows = []
            for r in ab_data["ablation_grid_9_runs"]:
                m = r["validation_metrics_uncalibrated"]
                rows.append(
                    {
                        "Feature Stage": r["feature_stage"],
                        "Feature Count": r["feature_count"],
                        "Model Family": r["model_family"],
                        "Val ROC-AUC": m["roc_auc"],
                        "Val PR-AUC": m["pr_auc"],
                        "Val F1": m["f1_score"],
                        "Val Brier": m["brier_score"],
                    }
                )
            st.markdown("#### M3 9-Run Supervised Ablation Study (`Train -> Validation`)")
            st.dataframe(pd.DataFrame(rows), use_container_width=True)

        p1, p2 = st.columns(2)
        if (M2_PLOTS_DIR / "pca_umap_projection.png").exists():
            p1.image(str(M2_PLOTS_DIR / "pca_umap_projection.png"), caption="M2 2D PCA Cluster Projection")
        if (M2_PLOTS_DIR / "cluster_radar_profiles.png").exists():
            p2.image(str(M2_PLOTS_DIR / "cluster_radar_profiles.png"), caption="M2 Persona Centroid Profiles")

        p3, p4 = st.columns(2)
        if (M3_PLOTS_DIR / "calibration_reliability_curve.png").exists():
            p3.image(str(M3_PLOTS_DIR / "calibration_reliability_curve.png"), caption="M3 Validation Calibration Curve")
        if (M3_PLOTS_DIR / "shap_global_beeswarm.png").exists():
            p4.image(str(M3_PLOTS_DIR / "shap_global_beeswarm.png"), caption="M3 Global TreeSHAP Importance (Log-Odds)")

        if (M3_PLOTS_DIR / "fairness_group_comparison.png").exists():
            st.image(str(M3_PLOTS_DIR / "fairness_group_comparison.png"), caption="M3 Demographic Fairness Audit (Test Split)")


if __name__ == "__main__":
    main()
