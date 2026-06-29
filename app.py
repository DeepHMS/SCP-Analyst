import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.decomposition import PCA
from sklearn.impute import KNNImputer
from sklearn.metrics import mean_squared_error
import umap.umap_ as umap
import io
import zipfile

st.set_page_config(page_title="SCP-Analyst", layout="wide")

# --- Helper Functions ---
def get_numeric_df(df):
    """Extracts only the sample columns (numeric) from the dataset."""
    cols_to_drop = ['Protein.Group', 'Genes']
    existing_drop = [c for c in cols_to_drop if c in df.columns]
    return df.drop(columns=existing_drop)

def print_metrics(df_num, title="Current Data Metrics"):
    """Prints number of blanks, samples, and features."""
    num_samples = df_num.shape[1]
    num_features = df_num.shape[0]
    blanks = df_num.isna().sum().sum()
    st.markdown(f"**{title}** ➔ **Samples:** {num_samples} | **Features:** {num_features} | **Missing Values (Blanks):** {blanks}")

def temp_impute_for_dr(df_num):
    """Temporary median imputation strictly for PCA/UMAP algorithms that fail with NaNs. 
    Does NOT replace NaNs with 0, and does NOT affect the actual dataset."""
    return df_num.T.fillna(df_num.T.median()).T.fillna(df_num.min().min())

def compute_tic_norm(df_num):
    tics = df_num.sum(axis=0, skipna=True)
    median_tic = tics.median()
    df_norm = (df_num / tics) * median_tic
    return df_norm

def plot_scatter_with_borders(df_plot, x_col, y_col, primary_grp, secondary_grp, primary_colors, secondary_colors, title, alpha, marker_size, border_size, highlight_groups=None):
    """Generates scatter plots where fill=Secondary Group and border=Primary Group. Supports greying out unselected."""
    fig = go.Figure()
    sec_groups = df_plot[secondary_grp].unique() if secondary_grp != "Nil" else ['All Samples']
    
    for sg in sec_groups:
        sub_df = df_plot[df_plot[secondary_grp] == sg] if secondary_grp != "Nil" else df_plot
        
        is_greyed_out = highlight_groups and len(highlight_groups) > 0 and sg not in highlight_groups
        
        if is_greyed_out:
            line_colors = '#D3D3D3'
            fill_color = '#EBEBEB'
            current_alpha = max(0.1, alpha - 0.4) # Dim the opacity for greyed out items
        else:
            line_colors = [primary_colors.get(pg, '#000000') for pg in sub_df[primary_grp]] if primary_grp != "Nil" else '#000000'
            fill_color = secondary_colors.get(sg, '#B0B0B0') if secondary_grp != "Nil" else secondary_colors.get('All Samples', '#3366CC')
            current_alpha = alpha
            
        fig.add_trace(go.Scatter(
            x=sub_df[x_col], y=sub_df[y_col], mode='markers', name=str(sg), opacity=current_alpha,
            marker=dict(color=fill_color, line=dict(color=line_colors, width=border_size), size=marker_size),
            text=sub_df['Sample_ID']
        ))
    fig.update_layout(title=title, xaxis_title=x_col, yaxis_title=y_col, template="plotly_white")
    return fig

def plot_umap_continuous(df_plot, x_col, y_col, primary_grp, primary_colors, expression_col, title, alpha, marker_size, border_size):
    """Generates a UMAP scatter plot continuously colored by feature expression."""
    fig = go.Figure()
    line_colors = [primary_colors.get(pg, '#000000') for pg in df_plot[primary_grp]] if primary_grp != "Nil" else '#000000'

    fig.add_trace(go.Scatter(
        x=df_plot[x_col], y=df_plot[y_col], mode='markers', opacity=alpha,
        marker=dict(
            color=df_plot[expression_col],
            colorscale='Viridis',
            showscale=True,
            line=dict(color=line_colors, width=border_size),
            size=marker_size,
            colorbar=dict(title="Log2 Expr")
        ),
        text=df_plot['Sample_ID'],
        hovertemplate="<b>%{text}</b><br>Expr: %{marker.color:.2f}<extra></extra>"
    ))
    fig.update_layout(title=title, xaxis_title=x_col, yaxis_title=y_col, template="plotly_white")
    return fig

def plot_sample_boxes(data_matrix, meta_filt, primary_grp, secondary_grp, primary_colors, secondary_colors, title):
    """Plots sample-wise distributions. Border = Primary, Fill = Secondary."""
    log_data = np.log2(data_matrix + 1)
    plot_samps = log_data.columns[:min(30, len(log_data.columns))] 
    melted = log_data[plot_samps].melt(var_name="Experiment_Name", value_name="Log2 Intensity")
    melted = melted.merge(meta_filt, on="Experiment_Name", how="left")
    
    fig = go.Figure()
    for samp in plot_samps:
        sub_df = melted[melted["Experiment_Name"] == samp]
        if sub_df.empty: continue
        
        p_val = sub_df[primary_grp].iloc[0] if primary_grp != "Nil" else None
        s_val = sub_df[secondary_grp].iloc[0] if secondary_grp != "Nil" else 'All Samples'
        
        line_col = primary_colors.get(p_val, '#000000') if p_val else '#000000'
        fill_col = secondary_colors.get(s_val, '#3366CC') if s_val else secondary_colors.get('All Samples', '#3366CC')
        samp_id = sub_df['Sample_ID'].iloc[0] if 'Sample_ID' in sub_df.columns else samp
        
        fig.add_trace(go.Box(
            y=sub_df["Log2 Intensity"], name=str(samp_id), fillcolor=fill_col,
            line=dict(color=line_col, width=2), marker=dict(color=line_col), showlegend=False
        ))
    fig.update_layout(title=title, xaxis_title="Samples", yaxis_title="Log2 Intensity", template="plotly_white")
    return fig

@st.cache_data
def get_best_k_elbow_cached(df_num):
    """Simulates an elbow plot to find the optimal k for kNN imputation."""
    missing_counts = df_num.isna().sum(axis=1)
    top_features = missing_counts.nsmallest(min(100, df_num.shape[0])).index
    dense_rows = df_num.loc[top_features].copy()
    dense_rows = dense_rows.apply(lambda row: row.fillna(row.median()), axis=1).fillna(0)
    
    np.random.seed(42)
    mask = np.random.rand(*dense_rows.shape) < 0.10
    masked_data = dense_rows.copy()
    mask_df = pd.DataFrame(mask, index=dense_rows.index, columns=dense_rows.columns)
    masked_data[mask_df] = np.nan
    
    k_values = list(range(1, 10, 2))
    errors = []
    true_vals = dense_rows.values[mask]
    
    for k in k_values:
        imputer = KNNImputer(n_neighbors=k)
        imputed_matrix = imputer.fit_transform(masked_data.T).T
        imputed_vals = imputed_matrix[mask] 
        mse = mean_squared_error(true_vals, imputed_vals)
        errors.append(mse)
        
    best_k = k_values[np.argmin(errors)]
    fig = go.Figure(data=go.Scatter(x=k_values, y=errors, mode='lines+markers', marker=dict(size=8, color='#FF4B4B')))
    fig.update_layout(title="kNN Elbow Plot (RMSE vs k)", xaxis_title="k (Neighbors)", yaxis_title="Mean Squared Error", height=300, template="plotly_white")
    return int(best_k), fig

# --- Modular UMAP View Renderer ---
def render_umap_view(view_id, umap_df, df_num, plot_df, meta_filt, primary_group, secondary_group_umap, primary_colors, umap_secondary_colors, umap_alpha, umap_marker_size, umap_border_size):
    st.subheader(f"Feature Selection (View {view_id})")
    gene_mode = st.radio(f"Select Features to Overlay:", 
        ["None (Use Secondary Group Color)", "All Features (Intensity Gradient)", "Specific Gene", "Multiple Genes (Text)"], 
        key=f"gmode_{view_id}")
    
    target_expression = None
    feature_name = ""
    
    if gene_mode == "All Features (Intensity Gradient)":
        target_expression = df_num.mean(axis=0, skipna=True)
        feature_name = "Average of All Features"
    elif gene_mode == "Specific Gene":
        gene_list = plot_df['Genes'].dropna().unique().tolist()
        sel_gene = st.selectbox(f"Search/Select Gene:", gene_list, key=f"sgene_{view_id}")
        if sel_gene:
            target_expression = df_num[plot_df['Genes'] == sel_gene].mean(axis=0, skipna=True)
            feature_name = sel_gene
    elif gene_mode == "Multiple Genes (Text)":
        genes_txt = st.text_area(f"Enter Genes (one per line):", key=f"mgene_{view_id}")
        g_list = [g.strip() for g in genes_txt.split('\n') if g.strip()]
        if len(g_list) >= 2:
            target_expression = df_num[plot_df['Genes'].isin(g_list)].mean(axis=0, skipna=True)
            feature_name = f"Average of {len(g_list)} Genes"
            
    # Highlight Group Logic
    highlight_groups = None
    if gene_mode == "None (Use Secondary Group Color)" and secondary_group_umap != "Nil":
        sec_vals_umap = meta_filt[secondary_group_umap].dropna().unique()
        highlight_groups = st.multiselect(f"Highlight Specific '{secondary_group_umap}' (Others turn grey):", sec_vals_umap, default=[], key=f"hl_{view_id}")
            
    # UMAP Plot Logic
    if target_expression is not None:
        expr_log2 = np.log2(target_expression.values + 1)
        umap_df_local = umap_df.copy()
        umap_df_local['Expression'] = expr_log2
        umap_df_clean = umap_df_local.dropna(subset=['Expression'])
        
        fig_umap = plot_umap_continuous(
            umap_df_clean, 'UMAP1', 'UMAP2', 
            primary_group, primary_colors, 'Expression', 
            f"UMAP Projection (Colored by {feature_name})",
            umap_alpha, umap_marker_size, umap_border_size
        )
    else:
        fig_umap = plot_scatter_with_borders(
            umap_df, 'UMAP1', 'UMAP2', 
            primary_group, secondary_group_umap, 
            primary_colors, umap_secondary_colors, "UMAP Projection",
            umap_alpha, umap_marker_size, umap_border_size, highlight_groups
        )
        
    # NOTE: Added key parameter here to prevent StreamlitDuplicateElementId error
    st.plotly_chart(fig_umap, use_container_width=True, key=f"umap_plot_{view_id}")
    
    # Feature Expression Box Plot Below UMAP
    if target_expression is not None and secondary_group_umap != "Nil":
        st.markdown(f"**Expression Distribution for {feature_name}**")
        expr_df = pd.DataFrame({'Experiment_Name': target_expression.index, 'Expression': target_expression.values})
        expr_df = expr_df.merge(meta_filt, on='Experiment_Name', how='left')
        expr_df['Log2 Expression'] = np.log2(expr_df['Expression'] + 1)
        expr_df = expr_df.dropna(subset=['Log2 Expression'])
        
        fig_box = px.box(expr_df, x=secondary_group_umap, y='Log2 Expression', color=secondary_group_umap, color_discrete_map=umap_secondary_colors, points="all", title=f"{feature_name} by {secondary_group_umap}")
        
        # NOTE: Added key parameter here to prevent StreamlitDuplicateElementId error
        st.plotly_chart(fig_box, use_container_width=True, key=f"box_plot_{view_id}")

# --- State Management ---
if 'step' not in st.session_state: st.session_state.step = 1
def next_step(step_num): st.session_state.step = step_num

if 'df_raw' not in st.session_state: st.session_state.df_raw = None
if 'meta' not in st.session_state: st.session_state.meta = None
if 'df_filtered' not in st.session_state: st.session_state.df_filtered = None
if 'meta_filtered' not in st.session_state: st.session_state.meta_filtered = None
if 'df_mv' not in st.session_state: st.session_state.df_mv = None
if 'df_norm' not in st.session_state: st.session_state.df_norm = None

if 'current_primary' not in st.session_state: st.session_state.current_primary = "Nil"
if 'current_filter' not in st.session_state: st.session_state.current_filter = "All"
if 'outlier_history' not in st.session_state: st.session_state.outlier_history = []

# ==========================================
# SIDEBAR SETUP
# ==========================================
st.sidebar.title("SCP-Analyst Setup")

data_file = st.sidebar.file_uploader("Upload Dataset CSV", type=['csv'])
meta_file = st.sidebar.file_uploader("Upload Metadata CSV", type=['csv'])

group_cols = []
primary_group = "Nil"
secondary_group = "Nil"
primary_colors = {}
secondary_colors = {}

if data_file and meta_file:
    if st.session_state.df_raw is None:
        df = pd.read_csv(data_file, na_values=["", "NA", "NaN", " "])
        meta = pd.read_csv(meta_file)
        if 'Protein.Group' not in df.columns or 'Genes' not in df.columns:
            st.sidebar.error("Dataset must contain 'Protein.Group' and 'Genes'.")
        elif 'Experiment_Name' not in meta.columns or 'Sample_ID' not in meta.columns:
            st.sidebar.error("Metadata must contain 'Experiment_Name' and 'Sample_ID'.")
        else:
            sample_cols = get_numeric_df(df).columns.tolist()
            meta_samples = meta['Experiment_Name'].tolist()
            missing_in_meta = list(set(sample_cols) - set(meta_samples))
            missing_in_data = list(set(meta_samples) - set(sample_cols))
            if not missing_in_meta and not missing_in_data:
                st.sidebar.success(f"✅ Matched {len(sample_cols)} samples.")
                st.session_state.df_raw = df
                st.session_state.meta = meta
                st.session_state.df_filtered = df.copy()
                st.session_state.meta_filtered = meta.copy()
                st.session_state.outlier_history = []
            else:
                st.sidebar.error("Sample mismatch. Check dataset/metadata.")

if st.session_state.meta is not None:
    meta = st.session_state.meta
    potential_groups = [c for c in meta.columns if c not in ['Experiment_Name', 'Sample_ID']]
    group_cols = st.sidebar.multiselect("Choose Grouping Headers", potential_groups, default=potential_groups)
    
    primary_group = st.sidebar.selectbox("Primary Group (Border Color)", ["Nil"] + group_cols)
    
    # --- DYNAMIC PRIMARY FILTERING ---
    primary_filter = "All"
    if primary_group != "Nil":
        unique_vals_p = meta[primary_group].dropna().unique()
        primary_filter = st.sidebar.selectbox(f"Filter analysis to specific '{primary_group}':", ["All"] + list(unique_vals_p))
        
    # Check if user changed the filter or the primary group, if so, reset the filtered states
    if primary_group != st.session_state.current_primary or primary_filter != st.session_state.current_filter:
        st.session_state.current_primary = primary_group
        st.session_state.current_filter = primary_filter
        st.session_state.outlier_history = [] # Reset history on filter change
        
        if primary_filter != "All":
            valid_samples = meta[meta[primary_group] == primary_filter]['Experiment_Name'].tolist()
            valid_samples_in_data = [s for s in valid_samples if s in st.session_state.df_raw.columns]
            st.session_state.df_filtered = pd.concat([st.session_state.df_raw[['Protein.Group', 'Genes']], st.session_state.df_raw[valid_samples_in_data]], axis=1)
            st.session_state.meta_filtered = meta[meta['Experiment_Name'].isin(valid_samples_in_data)]
        else:
            st.session_state.df_filtered = st.session_state.df_raw.copy()
            st.session_state.meta_filtered = meta.copy()
            
        st.session_state.df_mv = None
        st.session_state.df_norm = None
    # ----------------------------------
    
    secondary_group = st.sidebar.selectbox("Secondary Group (Fill Color)", ["Nil"] + group_cols)
    
    hex_colors = ['#E41A1C', '#377EB8', '#4DAF4A', '#984EA3', '#FF7F00', '#EEEE22', '#A65628', '#F781BF', '#999999', '#636EFA', '#EF553B', '#00CC96']
    
    if primary_group != "Nil":
        st.sidebar.markdown(f"**Colors for Primary Group ({primary_group})**")
        unique_vals_p = meta[primary_group].dropna().unique()
        for i, val in enumerate(unique_vals_p):
            primary_colors[val] = st.sidebar.color_picker(f"Border for {str(val)}", hex_colors[i % len(hex_colors)], key=f"p_{val}")
            
    if secondary_group != "Nil":
        st.sidebar.markdown(f"**Colors for Secondary Group ({secondary_group})**")
        unique_vals_s = meta[secondary_group].dropna().unique()
        for i, val in enumerate(unique_vals_s):
            secondary_colors[val] = st.sidebar.color_picker(f"Fill for {str(val)}", hex_colors[(i+3) % len(hex_colors)], key=f"s_{val}")
    else:
        secondary_colors['All Samples'] = st.sidebar.color_picker("Default Marker Fill Color", "#3366CC", key="s_all")

# ==========================================
# MAIN PAGE
# ==========================================
st.title("Single Cell Proteomics Analyst (SCP-Analyst)")

st.markdown("""
<div style='text-align: justify;'>
Single-cell proteomics (SCP) has emerged as a powerful complementary approach, enabling the direct measurement of proteins—the primary functional molecules within cells. Despite its immense potential, SCP data analysis remains challenging due to the need for streamlined, high-throughput, and user-friendly analytical workflows.
<br><br>
SCP-Analyst is a robust and rapid analysis platform designed to simplify single-cell proteomics data processing. It accepts minimally modified output files from DIA-NN and FragPipe, allowing researchers to seamlessly perform quality assessment, outlier detection, data preprocessing, missing value imputation, normalization, multi-group analysis, dimensionality reduction using UMAP, and clustering within a single framework. By integrating these essential analytical steps, SCP-Analyst accelerates the transition from raw proteomics data to meaningful biological insights.
</div>
<br>
<div style="font-size: 0.85em; color: gray;">
SCP-Analyst has been developed and is maintained by <a href="https://www.linkedin.com/in/deeptarup-biswas-039825178/" target="_blank">Dr. Deeptarup Biswas</a> at the FM Kirby Neurobiology Center, Boston Children's Hospital, and Harvard Medical School, USA. For inquiries, please contact Deeptarup.Biswas@childrens.harvard.edu.
</div>
""", unsafe_allow_html=True)
st.divider()

# --- Section 1: Summary ---
if st.session_state.step >= 1 and st.session_state.df_raw is not None:
    st.header("1. Data Summary")
    st.write("Overview of the uploaded Single-Cell Proteomics dataset.")
    df_num = get_numeric_df(st.session_state.df_filtered)
    print_metrics(df_num)
    
    if st.button("Next: PCA & Outliers", on_click=next_step, args=(2,)): pass
    st.divider()

# --- Section 2: PCA & Outliers ---
if st.session_state.step >= 2:
    st.header("2. PCA & Remove Outliers")
    st.write("Principal Component Analysis (PCA) helps visualize global variance and identify potential outliers.")
    with st.expander("Read more about PCA..."):
        st.markdown("""
        **What is PCA?** PCA reduces the dimensionality of large datasets, transforming a large set of variables into a smaller one that still contains most of the information.
        * **Principal Components (PC1, PC2):** The axes that capture the highest amount of variance (differences) among your samples.
        * **Variances:** The percentage shown on the axes indicates how much of the dataset's total variation is explained by that principal component.
        """)
        
    df_num = get_numeric_df(st.session_state.df_filtered)
    meta_filt = st.session_state.meta_filtered
    
    col1, col2 = st.columns([1, 1])
    with col1:
        st.subheader("PCA Plot")
        u1, u2, u3 = st.columns(3)
        alpha = u1.slider("Transparency", 0.1, 1.0, 0.8, key="pca_alpha")
        marker_size = u2.slider("Marker Size", 4, 30, 12, key="pca_msize")
        border_size = u3.slider("Marker Border Size", 0, 8, 2, key="pca_bsize")

        if df_num.shape[1] > 2:
            df_pca_input = temp_impute_for_dr(df_num).T
            pca = PCA(n_components=2)
            pcs = pca.fit_transform(df_pca_input)
            
            pca_df = pd.DataFrame(data=pcs, columns=[f'PC1 ({pca.explained_variance_ratio_[0]*100:.1f}%)', f'PC2 ({pca.explained_variance_ratio_[1]*100:.1f}%)'])
            pca_df['Experiment_Name'] = df_num.columns
            pca_df = pca_df.merge(meta_filt, on='Experiment_Name', how='left')
            
            fig_pca = plot_scatter_with_borders(
                pca_df, pca_df.columns[0], pca_df.columns[1], 
                primary_group, secondary_group, 
                primary_colors, secondary_colors, "PCA Projection",
                alpha, marker_size, border_size
            )
            st.plotly_chart(fig_pca, use_container_width=True)

    with col2:
        st.subheader("Remove Outliers")
        
        # Base count calculation for status logging
        if st.session_state.current_filter != "All":
            valid_samples = st.session_state.meta[st.session_state.meta[primary_group] == st.session_state.current_filter]['Experiment_Name'].tolist()
            baseline_count = len([s for s in valid_samples if s in st.session_state.df_raw.columns])
        else:
            baseline_count = st.session_state.df_raw.shape[1] - 2 
            
        curr_count = st.session_state.df_filtered.shape[1] - 2
        rem_count = baseline_count - curr_count
        
        c_status1, c_status2 = st.columns([3, 1])
        c_status1.info(f"**Samples Status:** {curr_count} active samples | {rem_count} samples removed.")
        
        if c_status2.button("⏪ Undo Last Removal"):
            if len(st.session_state.outlier_history) > 0:
                last_state = st.session_state.outlier_history.pop()
                st.session_state.df_filtered = last_state['df']
                st.session_state.meta_filtered = last_state['meta']
                st.rerun()
            else:
                st.warning("No previous history to undo.")

        st.markdown("---")
        use_id_filter = st.checkbox("1. Enter Sample_IDs to remove (one per line)")
        outlier_text = st.text_area("Sample_IDs:", disabled=not use_id_filter)
        
        use_prot_filter = st.checkbox("2. Remove samples with < X proteins")
        min_proteins = st.number_input("Min proteins:", min_value=0, value=0, disabled=not use_prot_filter)
        
        if st.button("Apply Filtering"):
            to_remove = []
            exp_to_remove = []
            low_prot_samps = []
            
            if use_id_filter:
                to_remove = [x.strip() for x in outlier_text.split('\n') if x.strip()]
                exp_to_remove = meta_filt[meta_filt['Sample_ID'].isin(to_remove)]['Experiment_Name'].tolist()
            
            if use_prot_filter:
                prot_counts = df_num.notna().sum()
                low_prot_samps = prot_counts[prot_counts < min_proteins].index.tolist()
                
            all_to_drop = list(set(exp_to_remove + low_prot_samps))
            valid_drops = [s for s in all_to_drop if s in df_num.columns]
            
            if len(valid_drops) > 0:
                st.session_state.outlier_history.append({
                    'df': st.session_state.df_filtered.copy(),
                    'meta': st.session_state.meta_filtered.copy()
                })
                
                st.session_state.df_filtered = st.session_state.df_filtered.drop(columns=valid_drops)
                st.session_state.meta_filtered = meta_filt[~meta_filt['Experiment_Name'].isin(valid_drops)]
                st.success(f"Removed {len(valid_drops)} samples.")
                st.rerun()
            else:
                st.info("No matching samples found to remove based on current criteria.")
            
    if st.button("Next: Imputation", on_click=next_step, args=(3,)): pass
    st.divider()

# --- Section 3: Imputation ---
if st.session_state.step >= 3:
    st.header("3. Missing Value Imputation")
    st.write("Address missing values (blanks) resulting from dropout events inherent to Single-Cell Proteomics mass spectrometry.")
    with st.expander("Read more about Filtering and kNN Imputation..."):
        st.markdown("""
        * **Filtering:** Removes proteins that are too sparse. e.g., A 50% threshold means a protein is kept only if it's detected in at least half of the samples.
        * **kNN (k-Nearest Neighbors):** Estimates missing protein values based on the 'k' most similar cells in the dataset.
        * **k Parameter:** The number of neighboring cells to consider. 
        * **Elbow Plot:** A diagnostic plot used to determine the optimal 'k'. It calculates the Root Mean Squared Error (RMSE) by artificially hiding known data and testing different 'k' values. The lowest point (or "elbow") represents the 'k' that yields the most accurate estimates.
        """)
        
    df_num = get_numeric_df(st.session_state.df_filtered)
    mv_option = st.selectbox("Imputation Method:", ["No Imputation", "Filtering Only", "No Filtering & kNN Estimation", "Filtering & kNN Estimation"])
    
    threshold = 0
    if "Filtering" in mv_option:
        threshold = st.slider("Filtering Threshold (% valid values required per feature):", 0, 100, 50)
        
    df_filtered_temp = df_num.copy()
    if "Filtering" in mv_option:
        thresh_count = int((threshold / 100.0) * df_filtered_temp.shape[1])
        valid_mask = df_filtered_temp.notna().sum(axis=1) >= thresh_count
        df_filtered_temp = df_filtered_temp.loc[valid_mask]

    manual_k = 5
    if "kNN" in mv_option:
        col_elbow, col_k = st.columns(2)
        with col_elbow:
            st.subheader("Diagnostic Elbow Plot")
            with st.spinner("Calculating optimal k..."):
                best_k, fig_elbow = get_best_k_elbow_cached(df_filtered_temp)
                st.plotly_chart(fig_elbow, use_container_width=True)
        with col_k:
            st.subheader("Imputation Settings & Metrics")
            st.info(f"**Optimal global k selected:** {best_k}")
            manual_k = st.slider("Modify k manually (optional):", 1, 15, int(best_k), step=2)
            st.markdown("---")
            print_metrics(df_num, "Pre-Imputation Metrics")
    else:
        print_metrics(df_num, "Pre-Imputation Metrics")

    if st.button("Run MV Processing"):
        df_mv_num = df_filtered_temp.copy()
        if "kNN" in mv_option:
            imputer = KNNImputer(n_neighbors=manual_k)
            df_mv_num = pd.DataFrame(imputer.fit_transform(df_mv_num.T).T, columns=df_mv_num.columns, index=df_mv_num.index)
        
        df_out = st.session_state.df_filtered.loc[df_mv_num.index, ['Protein.Group', 'Genes']].copy()
        df_out = pd.concat([df_out, df_mv_num], axis=1)
        st.session_state.df_mv = df_out
        st.success(f"Imputation completed using k={manual_k}!")
        
    if st.session_state.df_mv is not None:
        st.markdown("### Distribution Visualization")
        st.write("Box Plot Line/Border: Primary Group | Box Plot Fill: Secondary Group")
        
        n_groups = len(st.session_state.meta_filtered[secondary_group].unique()) if secondary_group != "Nil" else 1
        fig_raw = plot_sample_boxes(df_num, st.session_state.meta_filtered, primary_group, secondary_group, primary_colors, secondary_colors, "Raw Data")
        fig_mv = plot_sample_boxes(get_numeric_df(st.session_state.df_mv), st.session_state.meta_filtered, primary_group, secondary_group, primary_colors, secondary_colors, "MV Processed Data")
        
        if n_groups < 5:
            c1, c2 = st.columns(2)
            c1.plotly_chart(fig_raw, use_container_width=True)
            c2.plotly_chart(fig_mv, use_container_width=True)
        else:
            st.plotly_chart(fig_raw, use_container_width=True)
            st.plotly_chart(fig_mv, use_container_width=True)
            
        print_metrics(get_numeric_df(st.session_state.df_mv), "Post-Imputation Metrics")

    if st.button("Next: Normalization", on_click=next_step, args=(4,)): pass
    st.divider()

# --- Section 4: Normalization ---
if st.session_state.step >= 4:
    st.header("4. Normalization")
    st.write("Correct technical variability across mass spectrometry runs.")
    with st.expander("Read more about TIC Normalization..."):
        st.markdown("""
        * **TIC (Total Ion Current) Normalization:** This scales the protein intensities of each sample so that the total intensity sum (the TIC) is equal across all single cells. 
        * **Why?** Differences in sample loading, detector sensitivity, or ionization efficiency can cause uniform shifts in intensity. Normalizing to the median TIC ensures we are comparing true biological variations rather than technical artifacts.
        """)
        
    target_df = st.session_state.df_mv if st.session_state.df_mv is not None else st.session_state.df_filtered
    print_metrics(get_numeric_df(target_df), "Pre-Normalization Metrics")
    
    if st.button("Apply TIC Normalization"):
        df_num = get_numeric_df(target_df)
        df_norm_num = compute_tic_norm(df_num)
        df_norm = target_df[['Protein.Group', 'Genes']].copy()
        df_norm = pd.concat([df_norm, df_norm_num], axis=1)
        st.session_state.df_norm = df_norm
        
    if st.session_state.df_norm is not None:
        n_groups = len(st.session_state.meta_filtered[secondary_group].unique()) if secondary_group != "Nil" else 1
        
        fig_pre = plot_sample_boxes(get_numeric_df(target_df), st.session_state.meta_filtered, primary_group, secondary_group, primary_colors, secondary_colors, "Pre-Normalization")
        fig_post = plot_sample_boxes(get_numeric_df(st.session_state.df_norm), st.session_state.meta_filtered, primary_group, secondary_group, primary_colors, secondary_colors, "Post-Normalization")
        
        if n_groups < 5:
            c1, c2 = st.columns(2)
            c1.plotly_chart(fig_pre, use_container_width=True)
            c2.plotly_chart(fig_post, use_container_width=True)
        else:
            st.plotly_chart(fig_pre, use_container_width=True)
            st.plotly_chart(fig_post, use_container_width=True)
            
        print_metrics(get_numeric_df(st.session_state.df_norm), "Post-Normalization Metrics")

    if st.button("Next: UMAP & Exports", on_click=next_step, args=(5,)): pass
    st.divider()

# --- Section 5: UMAP & Exports ---
if st.session_state.step >= 5:
    st.header("5. UMAP & Feature Analysis")
    st.write("Visualize complex local structures and analyze specific protein expressions. The dual-view setup allows you to seamlessly compare different marker expressions side-by-side.")
    with st.expander("Read more about UMAP vs PCA..."):
        st.markdown("""
        * **UMAP (Uniform Manifold Approximation and Projection):** A powerful non-linear dimensionality reduction technique.
        * **Difference from PCA:** While PCA prioritizes preserving the *global* variance (large distances), UMAP is highly effective at preserving *local* neighborhood structures. This makes UMAP exceptionally good at clustering similar single cells together into visually distinct populations.
        """)
        
    data_source = st.selectbox("Select Data Source:", ["Raw (Filtered)", "MV Processed", "Normalized"])
    
    plot_df = None
    if data_source == "Raw (Filtered)": plot_df = st.session_state.df_filtered
    elif data_source == "MV Processed": plot_df = st.session_state.df_mv
    elif data_source == "Normalized": plot_df = st.session_state.df_norm
    
    if plot_df is not None:
        df_num = get_numeric_df(plot_df)
        meta_filt = st.session_state.meta_filtered
        
        secondary_group_umap = secondary_group
        umap_secondary_colors = secondary_colors
        
        st.markdown("---")
        st.subheader("UMAP Global Plot Controls")
        umap_a1, umap_a2, umap_a3 = st.columns(3)
        umap_alpha = umap_a1.slider("UMAP Transparency", 0.1, 1.0, 0.8, key="umap_alpha")
        umap_marker_size = umap_a2.slider("UMAP Marker Size", 4, 30, 10, key="umap_msize")
        umap_border_size = umap_a3.slider("UMAP Border Size", 0, 8, 2, key="umap_bsize")
        
        if df_num.shape[1] > 2:
            umap_input = temp_impute_for_dr(df_num).T
            reducer = umap.UMAP(random_state=42)
            embedding = reducer.fit_transform(umap_input)
            
            umap_df = pd.DataFrame(embedding, columns=['UMAP1', 'UMAP2'])
            umap_df['Experiment_Name'] = df_num.columns
            umap_df = umap_df.merge(meta_filt, on='Experiment_Name', how='left')
            
            # --- Side-by-Side UMAP Dual View ---
            u_col1, u_col2 = st.columns(2)
            
            with u_col1:
                render_umap_view(1, umap_df, df_num, plot_df, meta_filt, primary_group, secondary_group_umap, primary_colors, umap_secondary_colors, umap_alpha, umap_marker_size, umap_border_size)
                
            with u_col2:
                render_umap_view(2, umap_df, df_num, plot_df, meta_filt, primary_group, secondary_group_umap, primary_colors, umap_secondary_colors, umap_alpha, umap_marker_size, umap_border_size)

    st.divider()
    if st.button("Generate Download Package"):
        zip_buffer = io.BytesIO()
        with zipfile.ZipFile(zip_buffer, "w", zipfile.ZIP_DEFLATED) as zip_file:
            if st.session_state.df_filtered is not None:
                zip_file.writestr("Dataset_Filtered.csv", st.session_state.df_filtered.to_csv(index=False))
                zip_file.writestr("Metadata_Filtered.csv", st.session_state.meta_filtered.to_csv(index=False))
            if st.session_state.df_mv is not None:
                zip_file.writestr("Dataset_MV_Processed.csv", st.session_state.df_mv.to_csv(index=False))
            if st.session_state.df_norm is not None:
                zip_file.writestr("Dataset_Normalized.csv", st.session_state.df_norm.to_csv(index=False))
                
        st.download_button(label="📦 Download All Data ZIP", data=zip_buffer.getvalue(), file_name="SCP_Analysis_Export.zip", mime="application/zip")

# ==========================================
# FOOTER
# ==========================================
st.markdown("---")
st.markdown("""
<div style="font-size: 0.85em; color: gray; text-align: justify;">
SCP-Analyst has been developed and is maintained by <a href="https://www.linkedin.com/in/deeptarup-biswas-039825178/" target="_blank">Dr. Deeptarup Biswas</a>, FM Kirby Neurobiology Center, Boston Children's Hospital, and Harvard Medical School, USA. For inquiries, please contact Deeptarup.Biswas@childrens.harvard.edu. 
<br><br>
Disclaimer: SCP-Analyst is protected under the MIT License. The software is provided "as is", without warranty of any kind, express or implied. Users are free to use and distribute the software in accordance with the terms of the MIT License, while retaining appropriate copyright and license notices. 
<br><br>
Reference: If SCP-Analyst contributes to your research, publication, presentation, or analysis workflow, please acknowledge the tool and its developer, in the appropriate section of your work.
</div>
""", unsafe_allow_html=True)
